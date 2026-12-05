#include "hykem/cpu_workers.hpp"
#include "hykem/hybrid_cpu.hpp"

#ifdef HYKEM_TIMING_WITH_SCHEDULER
#include "hykem/scheduler.hpp"
#include "mlkem_batch_validation.hpp"
#endif

#include <sched.h>
#if defined(__x86_64__)
#include <x86intrin.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace hykem;

constexpr double threshold = 4.5;
constexpr double trend_final = 3.0;
constexpr double trend_step = 0.25;
constexpr unsigned seed = 203;
constexpr std::size_t warmup_pairs = 2048;
constexpr std::size_t block_pairs = 1024;
constexpr std::array<double, 4> quantiles{1.0, 0.99, 0.95, 0.90};
constexpr std::array<const char*, 4> crop_names{"raw", "p99", "p95", "p90"};
constexpr std::array<Group, 3> groups{Group::x25519_mlkem768, Group::p256_mlkem768, Group::p384_mlkem1024};
[[maybe_unused]] volatile unsigned sink = 0;

struct Options {
    std::size_t samples = 20000;
    int cpu = -1;
    bool quick = false;
    std::string arch = "sm_89", json, csv;
    std::array<std::string, 3> models;
};

std::size_t integer(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected an unsigned integer: " + value);
    return std::stoull(value);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--quick") {
            options.quick = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string value = argv[i];
        if (flag == "--samples") options.samples = integer(value);
        else if (flag == "--cpu") {
            const auto cpu = integer(value);
            if (cpu >= CPU_SETSIZE) throw std::invalid_argument("CPU ID exceeds affinity mask");
            options.cpu = static_cast<int>(cpu);
        } else if (flag == "--arch") options.arch = value;
        else if (flag == "--json") options.json = value;
        else if (flag == "--csv") options.csv = value;
        else if (flag == "--model-a") options.models[0] = value;
        else if (flag == "--model-b") options.models[1] = value;
        else if (flag == "--model-c") options.models[2] = value;
        else throw std::invalid_argument("unknown option " + flag);
    }
    if (options.samples < 1024 || options.samples % 2 != 0)
        throw std::invalid_argument("--samples requires an even count of at least 1024 per panel");
    if (options.arch.size() < 5 || options.arch.substr(0, 3) != "sm_" ||
        options.arch.find_first_not_of("0123456789", 3) != std::string::npos)
        throw std::invalid_argument("--arch must look like sm_89 or sm_120");
    if (!options.json.empty() && options.json == options.csv)
        throw std::invalid_argument("JSON and CSV paths must be distinct");
    return options;
}

int pin_cpu(int requested) {
    const auto allowed = cpu_affinity();
    if (allowed.empty()) throw std::runtime_error("empty CPU affinity");
    const auto cpu = requested < 0 ? allowed.front() : requested;
    if (std::find(allowed.begin(), allowed.end(), cpu) == allowed.end())
        throw std::invalid_argument("--cpu is outside current affinity");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0) throw std::runtime_error("pin timing thread");
    return cpu;
}

#if defined(__x86_64__)
constexpr auto timer_name = "lfence-serialized x86 TSC ticks";
std::uint64_t timestamp() {
    _mm_lfence();
    const auto ticks = __rdtsc();
    _mm_lfence();
    return ticks;
}
#else
constexpr auto timer_name = "steady_clock nanoseconds";
std::uint64_t timestamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

struct Moments {
    std::size_t n = 0;
    double mean = 0, m2 = 0;

    void add(double x) {
        const auto delta = x - mean;
        mean += delta / ++n;
        m2 += delta * (x - mean);
    }
};

struct Checkpoint {
    std::size_t samples, n_fixed, n_random;
    double t;
};

Checkpoint welch(std::size_t samples, const std::array<Moments, 2>& classes) {
    const auto& [fixed, random] = classes;
    const auto difference = fixed.mean - random.mean;
    double t = std::numeric_limits<double>::quiet_NaN();
    if (fixed.n >= 2 && random.n >= 2) {
        const auto denominator = std::sqrt(fixed.m2 / (double(fixed.n) * (fixed.n - 1)) +
                                           random.m2 / (double(random.n) * (random.n - 1)));
        if (denominator == 0) t = difference == 0 ? 0 : std::copysign(std::numeric_limits<double>::infinity(), difference);
        else t = difference / denominator;
    }
    return {samples, fixed.n, random.n, t};
}

void verify_statistic() {
    std::array<Moments, 2> classes;
    for (const auto value : {1.0, 3.0, 5.0}) {
        classes[0].add(value);
        classes[1].add(value + 3);
    }
    const auto result = welch(6, classes);
    if (result.n_fixed != 3 || result.n_random != 3 || std::abs(result.t + 3 / std::sqrt(8.0 / 3)) > 1e-12)
        throw std::logic_error("Welch statistic self-check failed");
}

struct Observation { std::uint64_t ticks; unsigned label; };

struct Cut {
    const char* name;
    std::uint64_t ceiling;
    std::vector<Checkpoint> checkpoints;
};

struct Panel {
    std::string_view group;
    const char* name;
    const char* scope;
    std::vector<Cut> cuts;
    double peak = 0;
    const char* peak_cut = "raw";
    std::size_t peak_sample_count = 0;
    bool trend = false;
    bool threshold_met = true;
};

bool diverges(const std::vector<Checkpoint>& points) {
    const auto final = points.back().t;
    if (!std::isfinite(final) || std::abs(final) < trend_final) return false;
    for (std::size_t i = 1; i < points.size(); ++i) {
        const auto previous = points[i - 1].t, current = points[i].t;
        if (!std::isfinite(previous) || !std::isfinite(current) || current * final <= 0 || previous * final <= 0 ||
            std::abs(current) - std::abs(previous) < trend_step) return false;
    }
    return true;
}

void analyze(Panel& panel, const std::vector<Observation>& observations) {
    std::vector<std::uint64_t> pooled;
    pooled.reserve(observations.size());
    for (const auto& observation : observations) pooled.push_back(observation.ticks);
    std::sort(pooled.begin(), pooled.end());
    const auto samples = observations.size();
    // Use pooled class-blind cutoffs and keep ties. Reuse each final pooled
    // cutoff at every chronological checkpoint to compare the same filter.
    for (std::size_t cut_index = 0; cut_index < quantiles.size(); ++cut_index) {
        auto& cut = panel.cuts.emplace_back(Cut{crop_names[cut_index],
            pooled[static_cast<std::size_t>(quantiles[cut_index] * (samples - 1))], {}});
        std::array<Moments, 2> classes;
        unsigned checkpoint = 1;
        for (std::size_t i = 0; i < samples; ++i) {
            const auto& item = observations[i];
            if (item.ticks <= cut.ceiling) classes[item.label].add(static_cast<double>(item.ticks));
            if (i + 1 == 2 * ((samples / 2) * checkpoint / 4)) {
                cut.checkpoints.push_back(welch(i + 1, classes));
                ++checkpoint;
            }
        }
        for (const auto& point : cut.checkpoints) {
            const auto magnitude = std::abs(point.t);
            panel.threshold_met &= std::isfinite(magnitude) && magnitude < threshold;
            if (panel.peak_sample_count == 0 || magnitude > panel.peak) {
                panel.peak = magnitude;
                panel.peak_cut = cut.name;
                panel.peak_sample_count = point.samples;
            }
        }
        panel.trend |= diverges(cut.checkpoints);
    }
}

struct IgnorePair { void operator()(unsigned, unsigned) const {} };

template<typename Generate, typename Stage, typename Measure, typename Check = IgnorePair>
Panel measure(std::size_t samples, Group group, const char* name, const char* scope,
              std::size_t input_size, Generate generate, Stage stage, Measure measured, Check check = {}) {
    std::mt19937_64 order(seed);
    std::vector<Observation> observations;
    observations.reserve(samples);
    SecretBytes input(2 * block_pairs * input_size);
    std::array<unsigned, 2 * block_pairs> labels{}, outputs{};
    std::array<std::uint64_t, 2 * block_pairs> durations{};
    const auto total_pairs = warmup_pairs + samples / 2;
    for (std::size_t base = 0; base < total_pairs; base += block_pairs) {
        const auto count = std::min(block_pairs, total_pairs - base);
        // Pre-generate both classes. The measurement loop never reads labels
        // or selects between class-specific memory sources.
        for (std::size_t pair = 0; pair < count; ++pair) {
            const auto first = static_cast<unsigned>(order() & 1);
            for (unsigned j = 0; j < 2; ++j) {
                const auto i = pair * 2 + j;
                labels[i] = first ^ j;
                generate(input.data() + i * input_size, labels[i]);
            }
        }
        for (std::size_t i = 0; i < count * 2; ++i) {
            stage(input.data() + i * input_size, base + i / 2);
            const auto begin = timestamp();
            const auto output = measured();
            const auto end = timestamp();
            outputs[i] = output;
            durations[i] = end - begin;
        }
        for (std::size_t pair = 0; pair < count; ++pair)
            check(outputs[2 * pair], outputs[2 * pair + 1]);
        if (base >= warmup_pairs) {
            for (std::size_t i = 0; i < count * 2; ++i) observations.push_back({durations[i], labels[i]});
        }
    }
    Panel panel{spec(group).name, name, scope, {}};
    analyze(panel, observations);
    return panel;
}

void random_bytes(unsigned char* out, std::size_t size, std::mt19937_64& generator) {
    for (std::size_t offset = 0; offset < size; offset += sizeof(std::uint64_t)) {
        const auto word = generator();
        std::memcpy(out + offset, &word, std::min(sizeof(word), size - offset));
    }
}

void make_test_secrets(unsigned char* out, std::size_t ecdhe_bytes, unsigned label, std::mt19937_64& generator) {
    if (label) random_bytes(out, ecdhe_bytes + 32, generator);
    else {
        std::fill_n(out, ecdhe_bytes, 0xa3);
        std::fill_n(out + ecdhe_bytes, 32, 0x58);
    }
}

Panel timing_hybrid(std::size_t samples, Group group) {
    SecretBytes ecdhe(spec(group).ecdhe_secret_bytes), kem(32);
    std::mt19937_64 generator(seed + 1);
    return measure(samples, group, "secret_concat_hkdf", "fixed versus random ECDHE and ML-KEM secrets",
        ecdhe.size() + kem.size(),
        [&](unsigned char* out, unsigned label) { make_test_secrets(out, ecdhe.size(), label, generator); },
        [&](const unsigned char* input, std::size_t) {
            std::memcpy(ecdhe.data(), input, ecdhe.size());
            std::memcpy(kem.data(), input + ecdhe.size(), kem.size());
        },
        [&] {
            const auto combined = combine_shared_secret(group, ecdhe, kem);
            const auto result = derive_hybrid_key(combined);
            const auto output = result.data()[0];
            sink = output;
            return output;
        });
}

template<typename Validate>
Panel timing_validation(std::size_t samples, Group group, const char* name, Validate validate) {
    const auto size = spec(group).kem_public_bytes;
    Bytes fixed(size, 0), operand(size);
    validate(fixed);
    const auto check_rejection = [&] {
        try { validate(fixed); }
        catch (const std::invalid_argument&) { return; }
        throw std::logic_error("FIPS 203 non-canonical key control failed");
    };
    // Set the first, then the final packed coefficient to q = 3329.
    fixed[0] = 1;
    fixed[1] = 0x0d;
    check_rejection();
    fixed[0] = fixed[1] = 0;
    fixed[size - 34] = 0x10;
    fixed[size - 33] = 0xd0;
    check_rejection();
    fixed[size - 34] = fixed[size - 33] = 0;
    std::mt19937_64 generator(seed + 2);
    std::uniform_int_distribution<unsigned> coefficient(0, 3328);
    return measure(samples, group, name, "public-input control: fixed versus random canonical keys", size,
        [&](unsigned char* out, unsigned label) {
            if (!label) {
                std::memcpy(out, fixed.data(), size);
                return;
            }
            for (std::size_t i = 0; i < size - 32; i += 3) {
                const auto a = coefficient(generator), b = coefficient(generator);
                out[i] = a & 255u;
                out[i + 1] = (a >> 8) | ((b & 15u) << 4);
                out[i + 2] = b >> 4;
            }
            random_bytes(out + size - 32, 32, generator);
        },
        [&](const unsigned char* input, std::size_t) { std::memcpy(operand.data(), input, size); },
        [&] { validate(operand); return 0; });
}

#ifdef HYKEM_TIMING_WITH_SCHEDULER
Panel timing_scheduler(std::size_t samples, Group group, const CostModel& model) {
    const SchedulerOptions options{SchedulingPolicy::sla_hybrid, 5000, 250, 16, 4, 16,
        2, 4096, 2, 10, 0.20, false, 0, 1000};
    constexpr std::array<unsigned, 9> work{1, 3, 4, 8, 16, 17, 32, 64, 128};
    constexpr std::array<double, 4> slack{1000, 1700, 2200, 4950};
    if (choose_gpu_batch(model, options, options.min_gpu_batch - 1, 5000, 0, 0) != 0 ||
        choose_gpu_batch(model, options, 32, 1000, 0, 0) != 0)
        throw std::logic_error("scheduler public admission control failed");
    const auto ecdhe_bytes = spec(group).ecdhe_secret_bytes;
    std::mt19937_64 generator(seed + 1);
    unsigned available = 0, active_gpu = 0;
    std::size_t cpu_active = 0;
    double remaining = 0;
    return measure(samples, group, "scheduler_gpu_admission", "fixed versus random unrelated secrets with identical public inputs per pair",
        ecdhe_bytes + 32,
        [&](unsigned char* out, unsigned label) { make_test_secrets(out, ecdhe_bytes, label, generator); },
        [&](const unsigned char* input, std::size_t pair) {
            available = std::min(work[pair % work.size()], model.batches.back().batch);
            remaining = slack[(pair / work.size()) % slack.size()];
            cpu_active = (pair / 5) % 17;
            active_gpu = (pair / 7) % 2;
            // Keep the unrelated test secret live outside the timed policy call.
            sink = input[0] ^ input[ecdhe_bytes];
        },
        [&] { return choose_gpu_batch(model, options, available, remaining, cpu_active, active_gpu); },
        [](unsigned left, unsigned right) {
            if (left != right) throw std::logic_error("scheduler changed a route for identical public inputs");
        });
}
#endif

void json_number(std::ostream& out, double value) {
    if (std::isfinite(value)) out << value;
    else out << "null";
}

bool clean(const Panel& panel) { return panel.threshold_met && !panel.trend; }

void write_json(std::ostream& out, const Options& options, int cpu, const std::vector<Panel>& panels) {
    out << std::setprecision(10) << std::boolalpha
        << "{\n  \"schema_version\": 1, \"arch\": \"" << options.arch << "\", \"cpu\": " << cpu
        << ", \"timer\": \"" << timer_name << "\",\n  \"quick\": " << options.quick
        << ", \"samples_per_panel\": " << options.samples << ", \"random_seed\": " << seed
        << ", \"warmup_pairs\": " << warmup_pairs << ", \"block_pairs\": " << block_pairs
        << ",\n  \"abs_t_threshold\": " << threshold
        << ", \"trend_final_abs_t\": " << trend_final << ", \"trend_min_step\": " << trend_step
        << ",\n  \"gate_passed\": " << std::all_of(panels.begin(), panels.end(), clean)
        << ",\n  \"interpretation\": \"Failure to detect a statistically significant timing difference is not a formal side-channel proof.\",\n"
           "  \"method\": \"Equal fixed/random sample counts, independently shuffled pair order, pregenerated blocks, Welch t, pooled upper-tail cutoffs with ties, four cumulative checkpoints.\",\n"
           "  \"panels\": [";
    for (std::size_t p = 0; p < panels.size(); ++p) {
        const auto& panel = panels[p];
        if (p) out << ',';
        out << "\n    {\"group\": \"" << panel.group << "\", \"experiment\": \"" << panel.name
            << "\", \"scope\": \"" << panel.scope << "\", \"peak_abs_t\": ";
        json_number(out, panel.peak);
        out << ", \"peak_crop\": \"" << panel.peak_cut << "\", \"peak_sample_count\": " << panel.peak_sample_count
            << ", \"threshold_met\": " << panel.threshold_met
            << ", \"diverging\": " << panel.trend << ", \"statistics\": [";
        for (std::size_t c = 0; c < panel.cuts.size(); ++c) {
            const auto& cut = panel.cuts[c];
            if (c) out << ',';
            out << "\n      {\"crop\": \"" << cut.name << "\", \"cutoff\": " << cut.ceiling << ", \"checkpoints\": [";
            for (std::size_t k = 0; k < cut.checkpoints.size(); ++k) {
                const auto& checkpoint = cut.checkpoints[k];
                if (k) out << ", ";
                out << "{\"samples\": " << checkpoint.samples << ", \"n_fixed\": " << checkpoint.n_fixed
                    << ", \"n_random\": " << checkpoint.n_random << ", \"t\": ";
                json_number(out, checkpoint.t);
                out << '}';
            }
            out << "]}";
        }
        out << "]}";
    }
    out << "\n  ]\n}\n";
}

void write_csv(std::ostream& out, const std::vector<Panel>& panels) {
    out << "group,experiment,crop,cutoff,samples,n_fixed,n_random,t,threshold_met,diverging\n" << std::setprecision(10);
    for (const auto& panel : panels)
        for (const auto& cut : panel.cuts)
            for (const auto& checkpoint : cut.checkpoints)
                out << panel.group << ',' << panel.name << ',' << cut.name << ',' << cut.ceiling << ','
                    << checkpoint.samples << ',' << checkpoint.n_fixed << ',' << checkpoint.n_random << ','
                    << checkpoint.t << ',' << panel.threshold_met << ',' << panel.trend << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Usage: test_dudect_timing [--samples N] [--quick] [--cpu ID] [--arch sm_89] "
                         "[--json FILE] [--csv FILE] [--model-a FILE --model-b FILE --model-c FILE]\n";
            return 0;
        }
        const auto options = parse_options(argc, argv);
        verify_statistic();
        const auto cpu = pin_cpu(options.cpu);
        std::vector<Panel> panels;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto group = groups[i];
            panels.push_back(timing_hybrid(options.samples, group));
            panels.push_back(timing_validation(options.samples, group, "scalar_ek_modulus", [&](const Bytes& key) {
                validate_kem_public_key(group, key.data(), key.size());
            }));
#ifdef HYKEM_TIMING_WITH_SCHEDULER
            panels.push_back(timing_validation(options.samples, group, "batch_ek_modulus", [&](const Bytes& key) {
                gpu_detail::validate_mlkem_batch(group, key.data(), 1);
            }));
            const auto model_path = options.models[i].empty() ? std::string(HYKEM_TIMING_MODEL_DIR) +
                "/cost_model_sm89_group_" + static_cast<char>('a' + i) + ".yaml" : options.models[i];
            const auto model = CostModel::load(model_path);
            if (model.arch != options.arch) throw std::invalid_argument("timing cost model architecture mismatch");
            panels.push_back(timing_scheduler(options.samples, group, model));
#endif
        }
        for (const auto& panel : panels)
            std::cout << panel.group << ' ' << panel.name << " n=" << options.samples << " peak_abs_t="
                      << panel.peak << " (" << panel.peak_cut << ", n=" << panel.peak_sample_count << ") diverging=" << std::boolalpha << panel.trend << '\n';
        if (!options.json.empty()) {
            std::ofstream report(options.json);
            write_json(report, options, cpu, panels);
            report.close();
            if (!report) throw std::runtime_error("write dudect JSON");
        }
        if (!options.csv.empty()) {
            std::ofstream report(options.csv);
            write_csv(report, panels);
            report.close();
            if (!report) throw std::runtime_error("write dudect CSV");
        }
        std::cout << "Failure to detect a statistically significant timing difference is not a formal side-channel proof.\n";
        return options.quick || std::all_of(panels.begin(), panels.end(), clean) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
