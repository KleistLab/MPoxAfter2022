#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

enum Status : int {
    SUSCEPTIBLE = 0,
    REDUCED = 1,
    EXPOSED_1 = 2,
    INFECTIOUS_1 = 3,
    DIAGNOSED = 4,
    RECOVERED_IMMUNE = 5,
    SUSCEPTIBLE_POST_INFECTION = 6,
    VACCINATED = 7,
    SUSCEPTIBLE_POST_VACCINE = 8,
    EXPOSED_2 = 9,
    INFECTIOUS_2 = 10
};

enum EventType : int {
    EDGE_REMOVE = 0,
    INCUBATION_1 = 1,
    INCUBATION_2 = 2,
    DIAGNOSIS_1 = 3,
    DIAGNOSIS_2 = 4,
    RECOVERY_1 = 5,
    RECOVERY_D = 6,
    RECOVERY_2 = 7,
    WANING_INFECTION = 8,
    WANING_VACCINE = 9,
    VACCINATION_1_S = 10,
    VACCINATION_1_R = 11,
    VACCINATION_2 = 12,
    IMPORT = 13,
    BEHAVIOUR_RETURN = 14,
    SNAPSHOT = 15,
    PARAMETER_CHANGE = 16,
    CALENDAR_WEEK = 17
};

struct Event {
    double time;
    std::uint64_t sequence;
    int type;
    int first;
    int second;
    int infection_id;
    std::uint64_t edge_generation;
    std::uint64_t diagnosis_generation;
};

struct LaterEvent {
    bool operator()(const Event& left, const Event& right) const {
        if (left.time != right.time) {
            return left.time > right.time;
        }
        return left.sequence > right.sequence;
    }
};

class Fenwick {
public:
    explicit Fenwick(std::size_t size = 0)
        : values_(size, 0.0), tree_(size + 1, 0.0), total_(0.0) {}

    void set(std::size_t index, double value) {
        const double delta = value - values_[index];
        if (delta == 0.0) {
            return;
        }
        values_[index] = value;
        total_ += delta;
        for (std::size_t i = index + 1; i < tree_.size(); i += i & (~i + 1)) {
            tree_[i] += delta;
        }
    }

    std::size_t sample(double unit_draw) const {
        double target = unit_draw * total_;
        std::size_t index = 0;
        std::size_t bit = 1;
        while ((bit << 1) < tree_.size()) {
            bit <<= 1;
        }
        while (bit != 0) {
            const std::size_t next = index + bit;
            if (next < tree_.size() && tree_[next] <= target) {
                target -= tree_[next];
                index = next;
            }
            bit >>= 1;
        }
        if (index >= values_.size()) {
            return values_.size() - 1;
        }
        return index;
    }

    double total() const { return total_; }

private:
    std::vector<double> values_;
    std::vector<double> tree_;
    double total_;
};

struct Settings {
    double scale_e = 1.0;
    double brf = 0.031275514799677356;
    double return_rate = 0.03;
    double ve = 0.0;
    double ve_i = 0.0;
    double dpsi = 1.0;
    double infectiousness_2nd_factor = 1.0;
    double long_mpox_prob = 0.0;
    double long_mpox_min_days = 28.0;
    double long_mpox_max_days = 180.0;
    double days_per_time_unit = 7.0;
    double x01 = 80.0;
    double x02 = 673.0;
    double x0inf = 1500.0;
    double f1 = 0.89;
    double f2 = 0.94;
    double delta_s = 0.23;
    double delta_l = 0.0028;
    double ic50 = 23.980360677686917;
    double network_warmup = 5.0;
    double diagnosis_behaviour_factor = 0.0;
    double diag_2nd_factor = 1.0;
    double initial_seed_min_degree = 5.0;
    int initial_infections = 2;
    int max_events = 100000000;
    bool record_events = true;
    bool record_transmissions = true;
    bool record_network_events = false;
    double parameter_change_time = -1.0;
    double post_beta = 0.0;
    double post_diagnosis_rate = 0.0;
    double post_dpsi = 1.0;
    double post_infectiousness_2nd_factor = 1.0;
    double post_long_mpox_prob = 0.0;
    double post_diag_2nd_factor = 1.0;
    std::uint64_t post_seed = 0;
    bool has_post_beta = false;
    bool has_post_diagnosis_rate = false;
    bool has_post_dpsi = false;
    bool has_post_infectiousness_2nd_factor = false;
    bool has_post_long_mpox_prob = false;
    bool has_post_diag_2nd_factor = false;
    bool has_post_seed = false;
};

static double get_double(const py::dict& values, const char* key, double fallback) {
    return values.contains(key) ? values[key].cast<double>() : fallback;
}

static int get_int(const py::dict& values, const char* key, int fallback) {
    return values.contains(key) ? values[key].cast<int>() : fallback;
}

static bool get_bool(const py::dict& values, const char* key, bool fallback) {
    return values.contains(key) ? values[key].cast<bool>() : fallback;
}

static Settings parse_settings(const py::dict& values) {
    Settings settings;
    settings.scale_e = get_double(values, "scale_E", settings.scale_e);
    settings.brf = get_double(values, "brf", settings.brf);
    settings.return_rate = get_double(values, "return_rate", settings.return_rate);
    settings.ve = get_double(values, "ve", settings.ve);
    settings.ve_i = get_double(values, "ve_I", settings.ve_i);
    settings.dpsi = get_double(values, "dpsi", settings.dpsi);
    settings.infectiousness_2nd_factor =
        get_double(values, "infectiousness_2nd_factor", settings.infectiousness_2nd_factor);
    settings.long_mpox_prob =
        get_double(values, "long_mpox_prob", settings.long_mpox_prob);
    settings.long_mpox_min_days =
        get_double(values, "long_mpox_min_days", settings.long_mpox_min_days);
    settings.long_mpox_max_days =
        get_double(values, "long_mpox_max_days", settings.long_mpox_max_days);
    settings.days_per_time_unit =
        get_double(values, "days_per_time_unit", settings.days_per_time_unit);
    settings.x01 = get_double(values, "x01", settings.x01);
    settings.x02 = get_double(values, "x02", settings.x02);
    settings.x0inf = get_double(values, "x0inf", settings.x0inf);
    settings.f1 = get_double(values, "f1", settings.f1);
    settings.f2 = get_double(values, "f2", settings.f2);
    settings.delta_s = get_double(values, "delta_s", settings.delta_s);
    settings.delta_l = get_double(values, "delta_l", settings.delta_l);
    settings.ic50 = get_double(values, "ic50", settings.ic50);
    settings.network_warmup =
        get_double(values, "network_warmup", settings.network_warmup);
    settings.diagnosis_behaviour_factor =
        get_double(values, "diagnosis_behaviour_factor", settings.diagnosis_behaviour_factor);
    settings.diag_2nd_factor =
        get_double(values, "diag_2nd_factor", settings.diag_2nd_factor);
    settings.initial_seed_min_degree =
        get_double(values, "initial_seed_min_degree", settings.initial_seed_min_degree);
    settings.initial_infections =
        get_int(values, "I0", settings.initial_infections);
    settings.max_events = get_int(values, "max_events", settings.max_events);
    settings.record_events = get_bool(values, "record_events", settings.record_events);
    settings.record_transmissions =
        get_bool(values, "record_transmissions", settings.record_transmissions);
    settings.record_network_events =
        get_bool(values, "record_network_events", settings.record_network_events);
    settings.parameter_change_time =
        get_double(values, "parameter_change_time", settings.parameter_change_time);
    settings.has_post_beta = values.contains("post_beta");
    settings.post_beta = get_double(values, "post_beta", settings.post_beta);
    settings.has_post_diagnosis_rate = values.contains("post_diagnosis_rate");
    settings.post_diagnosis_rate =
        get_double(values, "post_diagnosis_rate", settings.post_diagnosis_rate);
    settings.has_post_dpsi = values.contains("post_dpsi");
    settings.post_dpsi = get_double(values, "post_dpsi", settings.post_dpsi);
    settings.has_post_infectiousness_2nd_factor =
        values.contains("post_infectiousness_2nd_factor");
    settings.post_infectiousness_2nd_factor = get_double(
        values, "post_infectiousness_2nd_factor",
        settings.post_infectiousness_2nd_factor
    );
    settings.has_post_long_mpox_prob = values.contains("post_long_mpox_prob");
    settings.post_long_mpox_prob =
        get_double(values, "post_long_mpox_prob", settings.post_long_mpox_prob);
    settings.has_post_diag_2nd_factor = values.contains("post_diag_2nd_factor");
    settings.post_diag_2nd_factor =
        get_double(values, "post_diag_2nd_factor", settings.post_diag_2nd_factor);
    settings.has_post_seed = values.contains("post_seed");
    settings.post_seed =
        settings.has_post_seed ? values["post_seed"].cast<std::uint64_t>() : 0;
    return settings;
}

class Simulator {
public:
    Simulator(
        std::vector<double> degrees,
        std::vector<double> lambda_plus,
        std::vector<double> lambda_minus,
        std::vector<int> behaviour_reduced,
        std::vector<int> vaccination_first,
        std::vector<int> vaccination_second,
        std::vector<int> imports,
        py::dict parameters,
        double beta,
        double gamma,
        double diagnosis_rate,
        double end_time,
        std::uint64_t seed,
        std::vector<double> seed_degrees
    )
        : degrees_(std::move(degrees)),
          seed_degrees_(std::move(seed_degrees)),
          lambda_plus_base_(std::move(lambda_plus)),
          lambda_minus_(std::move(lambda_minus)),
          behaviour_initial_(std::move(behaviour_reduced)),
          vaccination_first_(std::move(vaccination_first)),
          vaccination_second_(std::move(vaccination_second)),
          imports_timeline_(std::move(imports)),
          settings_(parse_settings(parameters)),
          beta_(beta),
          gamma_(gamma),
          diagnosis_rate_(diagnosis_rate),
          end_time_(end_time),
          rng_(seed),
          adjacency_(degrees_.size()),
          edge_count_(0),
          statuses_(degrees_.size(), SUSCEPTIBLE),
          infection_ids_(degrees_.size(), 0),
          infection_rounds_(degrees_.size(), 0),
          diagnosis_generations_(degrees_.size(), 0),
          recovery_times_(degrees_.size(), std::numeric_limits<double>::infinity()),
          infectiousness_(degrees_.size(), 0.0),
          susceptibility_(degrees_.size(), 1.0),
          neighbour_infectiousness_(degrees_.size(), 0.0),
          lambda_plus_current_(degrees_.size(), 0.0),
          isolated_(degrees_.size(), false),
          behaviour_reduced_current_(degrees_.size(), false),
          ever_immunized_(degrees_.size(), false),
          infection_sources_(degrees_.size(), -1),
          infection_sampler_(degrees_.size()),
          import_sampler_(degrees_.size()),
          endpoint_sampler_(degrees_.size()),
          next_sequence_(0),
          next_edge_generation_(0),
          next_infection_id_(1),
          pending_imports_(0),
          total_degree_(0.0),
          sum_lambda_plus_(0.0),
          sum_lambda_plus_squares_(0.0),
          cumulative_infections_(0),
          cumulative_diagnoses_(0),
          total_immunized_(0),
          processed_events_(0) {
        validate_inputs();
        initialize_agents();
    }

    py::dict run() {
        warm_network();
        initialize_epidemic();
        schedule_calendars();
        save_snapshot(0.0);

        while (time_ < end_time_) {
            if (processed_events_ >= static_cast<std::uint64_t>(settings_.max_events)) {
                throw std::runtime_error(
                    "max_events reached; increase the limit or inspect network rates"
                );
            }

            const double infection_rate = beta_ * infection_sampler_.total();
            const double network_birth_rate = std::max(
                0.0, 0.5 * (sum_lambda_plus_ * sum_lambda_plus_ -
                            sum_lambda_plus_squares_)
            );
            const double import_rate =
                total_degree_ > 0.0
                    ? beta_ * pending_imports_ * import_sampler_.total() / total_degree_
                    : 0.0;
            const double global_rate = infection_rate + network_birth_rate + import_rate;

            const double stochastic_time =
                global_rate > 0.0 ? time_ + exponential(global_rate) : kInfinity;
            const double queued_time = events_.empty() ? kInfinity : events_.top().time;

            if (std::min(stochastic_time, queued_time) >= end_time_) {
                time_ = end_time_;
                break;
            }

            if (stochastic_time < queued_time) {
                time_ = stochastic_time;
                ++processed_events_;
                const double draw = uniform() * global_rate;
                if (draw < infection_rate) {
                    transmit();
                } else if (draw < infection_rate + network_birth_rate) {
                    propose_edge();
                } else {
                    import_infection();
                }
            } else {
                const Event event = events_.top();
                events_.pop();
                time_ = event.time;
                ++processed_events_;
                process_event(event);
            }
        }
        if (trajectory_.empty() || std::get<0>(trajectory_.back()) != end_time_) {
            save_snapshot(end_time_);
        }

        py::dict result;
        result["events"] = disease_events_;
        result["transmissions"] = transmission_events_;
        result["trajectory"] = trajectory_;
        result["network_events"] = network_events_;
        result["total_immunized"] = total_immunized_;
        result["processed_events"] = processed_events_;
        result["final_edge_count"] = edge_count_;
        return result;
    }

private:
    static constexpr double kInfinity = std::numeric_limits<double>::infinity();

    std::vector<double> degrees_;
    std::vector<double> seed_degrees_;
    std::vector<double> lambda_plus_base_;
    std::vector<double> lambda_minus_;
    std::vector<int> behaviour_initial_;
    std::vector<int> vaccination_first_;
    std::vector<int> vaccination_second_;
    std::vector<int> imports_timeline_;
    Settings settings_;
    double beta_;
    double gamma_;
    double diagnosis_rate_;
    double end_time_;
    std::mt19937_64 rng_;
    std::vector<int> vaccination_eligible_;

    std::vector<std::vector<int>> adjacency_;
    std::unordered_set<std::uint64_t> edges_;
    std::unordered_map<std::uint64_t, std::uint64_t> edge_generations_;
    std::size_t edge_count_;
    std::vector<int> statuses_;
    std::vector<int> infection_ids_;
    std::vector<int> infection_rounds_;
    std::vector<std::uint64_t> diagnosis_generations_;
    std::vector<double> recovery_times_;
    std::vector<double> infectiousness_;
    std::vector<double> susceptibility_;
    std::vector<double> neighbour_infectiousness_;
    std::vector<double> lambda_plus_current_;
    std::vector<bool> isolated_;
    std::vector<bool> behaviour_reduced_current_;
    std::vector<bool> ever_immunized_;
    std::vector<int> infection_sources_;

    Fenwick infection_sampler_;
    Fenwick import_sampler_;
    Fenwick endpoint_sampler_;
    std::priority_queue<Event, std::vector<Event>, LaterEvent> events_;
    std::uint64_t next_sequence_;
    std::uint64_t next_edge_generation_;
    int next_infection_id_;
    int pending_imports_;
    double time_ = 0.0;
    double total_degree_;
    double sum_lambda_plus_;
    double sum_lambda_plus_squares_;
    int cumulative_infections_;
    int cumulative_diagnoses_;
    int total_immunized_;
    std::uint64_t processed_events_;

    std::vector<std::tuple<double, int, int, int, double, int>> disease_events_;
    std::vector<std::tuple<double, int, int, int>> transmission_events_;
    std::vector<std::tuple<double, int, int, int, int, int, int, int, int, std::size_t, double>>
        trajectory_;
    std::vector<std::tuple<double, int, int, int>> network_events_;

    std::vector<double> vaccine_waning_1_;
    std::vector<double> vaccine_waning_2_;
    std::vector<double> infection_waning_;

    double uniform() {
        return std::generate_canonical<double, 53>(rng_);
    }

    double exponential(double rate) {
        if (rate <= 0.0) {
            return kInfinity;
        }
        return -std::log1p(-uniform()) / rate;
    }

    double erlang(int shape, double scale) {
        if (scale <= 0.0) {
            return 0.0;
        }
        double value = 0.0;
        for (int i = 0; i < shape; ++i) {
            value += -std::log1p(-uniform()) * scale;
        }
        return value;
    }

    void validate_inputs() {
        const std::size_t n = degrees_.size();
        if (n == 0) {
            throw std::invalid_argument("population must not be empty");
        }
        if (lambda_plus_base_.size() != n || lambda_minus_.size() != n ||
            behaviour_initial_.size() != n ||
            (!seed_degrees_.empty() && seed_degrees_.size() != n)) {
            throw std::invalid_argument(
                "degrees, seed degrees, edge rates, and behaviour flags must have equal lengths"
            );
        }
        if (!std::isfinite(beta_) || !std::isfinite(gamma_) ||
            !std::isfinite(diagnosis_rate_) || !std::isfinite(end_time_) ||
            beta_ < 0.0 || gamma_ <= 0.0 || diagnosis_rate_ < 0.0 || end_time_ < 0.0) {
            throw std::invalid_argument(
                "beta and diagnosis_rate must be non-negative; gamma must be positive; "
                "end_time must be non-negative"
            );
        }
        const double setting_values[] = {
            settings_.scale_e,
            settings_.brf,
            settings_.return_rate,
            settings_.ve,
            settings_.ve_i,
            settings_.dpsi,
            settings_.infectiousness_2nd_factor,
            settings_.long_mpox_prob,
            settings_.long_mpox_min_days,
            settings_.long_mpox_max_days,
            settings_.days_per_time_unit,
            settings_.x01,
            settings_.x02,
            settings_.x0inf,
            settings_.f1,
            settings_.f2,
            settings_.delta_s,
            settings_.delta_l,
            settings_.ic50,
            settings_.network_warmup,
            settings_.diagnosis_behaviour_factor,
            settings_.diag_2nd_factor,
            settings_.initial_seed_min_degree,
            settings_.parameter_change_time,
            settings_.post_beta,
            settings_.post_diagnosis_rate,
            settings_.post_dpsi,
            settings_.post_infectiousness_2nd_factor,
            settings_.post_long_mpox_prob,
            settings_.post_diag_2nd_factor,
        };
        if (std::any_of(std::begin(setting_values), std::end(setting_values),
                        [](double value) { return !std::isfinite(value); })) {
            throw std::invalid_argument("simulation parameters must be finite");
        }
        if (settings_.scale_e < 0.0 || settings_.brf < 0.0 ||
            settings_.return_rate < 0.0 || settings_.ve < 0.0 ||
            settings_.ve > 1.0 || settings_.ve_i < 0.0 || settings_.ve_i > 1.0 ||
            settings_.dpsi <= 0.0 || settings_.long_mpox_prob < 0.0 ||
            settings_.long_mpox_prob > 1.0 || settings_.network_warmup < 0.0 ||
            settings_.diagnosis_behaviour_factor < 0.0 ||
            settings_.diagnosis_behaviour_factor > 1.0 ||
            settings_.initial_seed_min_degree < 0.0 ||
            settings_.infectiousness_2nd_factor < 0.0 ||
            settings_.long_mpox_min_days < 0.0 ||
            settings_.days_per_time_unit <= 0.0 || settings_.x01 < 0.0 ||
            settings_.x02 < 0.0 || settings_.x0inf < 0.0 ||
            settings_.f1 < 0.0 || settings_.f1 > 1.0 ||
            settings_.f2 < 0.0 || settings_.f2 > 1.0 ||
            settings_.delta_s < 0.0 || settings_.delta_l < 0.0 ||
            settings_.ic50 < 0.0 ||
            settings_.diag_2nd_factor <= 0.0 ||
            settings_.initial_infections < 0 || settings_.max_events < 1) {
            throw std::invalid_argument("invalid simulation parameter value");
        }
        if (settings_.long_mpox_max_days < settings_.long_mpox_min_days) {
            throw std::invalid_argument("long_mpox_max_days must be >= long_mpox_min_days");
        }
        if (settings_.parameter_change_time < -1.0 ||
            (settings_.parameter_change_time >= 0.0 &&
             settings_.parameter_change_time > end_time_) ||
            (settings_.parameter_change_time >= 0.0 &&
             settings_.parameter_change_time !=
                 std::floor(settings_.parameter_change_time)) ||
            (settings_.has_post_beta && settings_.post_beta < 0.0) ||
            (settings_.has_post_diagnosis_rate &&
             settings_.post_diagnosis_rate < 0.0) ||
            (settings_.has_post_dpsi && settings_.post_dpsi <= 0.0) ||
            (settings_.has_post_infectiousness_2nd_factor &&
             settings_.post_infectiousness_2nd_factor < 0.0) ||
            (settings_.has_post_long_mpox_prob &&
             (settings_.post_long_mpox_prob < 0.0 ||
              settings_.post_long_mpox_prob > 1.0)) ||
            (settings_.has_post_diag_2nd_factor &&
             settings_.post_diag_2nd_factor <= 0.0)) {
            throw std::invalid_argument("invalid post-cutoff parameter value");
        }
        if (std::any_of(degrees_.begin(), degrees_.end(),
                        [](double value) { return value < 0.0 || !std::isfinite(value); }) ||
            std::any_of(seed_degrees_.begin(), seed_degrees_.end(),
                        [](double value) { return value < 0.0 || !std::isfinite(value); }) ||
            std::any_of(lambda_plus_base_.begin(), lambda_plus_base_.end(),
                        [](double value) { return value < 0.0 || !std::isfinite(value); }) ||
            std::any_of(lambda_minus_.begin(), lambda_minus_.end(),
                        [](double value) { return value < 0.0 || !std::isfinite(value); })) {
            throw std::invalid_argument("degrees and edge rates must be finite and non-negative");
        }
        if (std::any_of(behaviour_initial_.begin(), behaviour_initial_.end(),
                        [](int value) { return value != 0 && value != 1; })) {
            throw std::invalid_argument("behaviour flags must contain only 0 or 1");
        }
        if (std::any_of(vaccination_first_.begin(), vaccination_first_.end(),
                        [](int value) { return value < 0; }) ||
            std::any_of(vaccination_second_.begin(), vaccination_second_.end(),
                        [](int value) { return value < 0; }) ||
            std::any_of(imports_timeline_.begin(), imports_timeline_.end(),
                        [](int value) { return value < 0; })) {
            throw std::invalid_argument("vaccine and import schedules must be non-negative");
        }
        if (settings_.initial_infections > static_cast<int>(n)) {
            throw std::invalid_argument("I0 must not exceed the population size");
        }
        for (double degree : degrees_) {
            total_degree_ += degree;
        }
        if (settings_.max_events < 1) {
            throw std::invalid_argument("max_events must be positive");
        }
        build_waning_distributions();
    }

    void initialize_agents() {
        const std::size_t n = degrees_.size();
        for (std::size_t i = 0; i < n; ++i) {
            const double initial_lambda =
                lambda_plus_base_[i] * (behaviour_initial_[i] ? settings_.brf : 1.0);
            lambda_plus_current_[i] = initial_lambda;
            sum_lambda_plus_ += initial_lambda;
            sum_lambda_plus_squares_ += initial_lambda * initial_lambda;
            endpoint_sampler_.set(i, initial_lambda);
            if (behaviour_initial_[i]) {
                statuses_[i] = REDUCED;
                behaviour_reduced_current_[i] = true;
            }
            import_sampler_.set(i, static_cast<double>(degrees_[i]));
        }
        if (!std::isfinite(sum_lambda_plus_) ||
            !std::isfinite(sum_lambda_plus_squares_) ||
            !std::isfinite(sum_lambda_plus_ * sum_lambda_plus_)) {
            throw std::invalid_argument("aggregate edge-formation rate is not finite");
        }
    }

    void build_waning_distributions() {
        constexpr int horizon = 52 * 4;
        vaccine_waning_1_.reserve(horizon);
        vaccine_waning_2_.reserve(horizon);
        infection_waning_.reserve(horizon);
        for (int week = 0; week < horizon; ++week) {
            vaccine_waning_1_.push_back(waning_ecdf(week, settings_.x01, settings_.f1));
            vaccine_waning_2_.push_back(waning_ecdf(week, settings_.x02, settings_.f2));
            infection_waning_.push_back(waning_ecdf(week, settings_.x0inf, settings_.f2));
        }
    }

    double waning_ecdf(int week, double x0, double fraction) const {
        const double concentration =
            x0 * fraction * std::exp(-settings_.delta_s * week) +
            x0 * (1.0 - fraction) * std::exp(-settings_.delta_l * week);
        const double efficacy =
            settings_.ic50 > 0.0 ? concentration / (concentration + settings_.ic50) : 1.0;
        return 1.0 - efficacy;
    }

    double sample_waning(const std::vector<double>& ecdf) {
        const double draw = uniform();
        const auto iterator = std::upper_bound(ecdf.begin(), ecdf.end(), draw);
        return static_cast<double>(std::distance(ecdf.begin(), iterator));
    }

    std::uint64_t edge_key(int first, int second) const {
        const std::uint32_t low = static_cast<std::uint32_t>(std::min(first, second));
        const std::uint32_t high = static_cast<std::uint32_t>(std::max(first, second));
        return (static_cast<std::uint64_t>(low) << 32) | high;
    }

    bool has_edge(int first, int second) const {
        return edges_.find(edge_key(first, second)) != edges_.end();
    }

    void push_event(double event_time, int type, int first = -1, int second = -1,
                    int infection_id = 0, std::uint64_t edge_generation = 0) {
        if (!std::isfinite(event_time)) {
            return;
        }
        events_.push(Event{
            event_time, next_sequence_++, type, first, second, infection_id,
            edge_generation, 0
        });
    }

    void push_diagnosis_event(double event_time, int type, int agent,
                              int infection_id, std::uint64_t generation) {
        if (!std::isfinite(event_time)) {
            return;
        }
        events_.push(Event{
            event_time, next_sequence_++, type, agent, -1, infection_id, 0, generation
        });
    }

    void record(int event, int agent, int source, int infection_id, double event_time) {
        const double degree = agent >= 0 ? degrees_[static_cast<std::size_t>(agent)] : -1.0;
        if (settings_.record_events) {
            disease_events_.emplace_back(event_time, event, agent, source, degree, infection_id);
        }
    }

    void save_snapshot(double snapshot_time) {
        int susceptible = 0;
        int exposed = 0;
        int infectious = 0;
        int diagnosed = 0;
        int recovered = 0;
        int vaccinated = 0;
        for (const int status : statuses_) {
            switch (status) {
                case SUSCEPTIBLE:
                case REDUCED:
                case SUSCEPTIBLE_POST_INFECTION:
                case SUSCEPTIBLE_POST_VACCINE:
                    ++susceptible;
                    break;
                case EXPOSED_1:
                case EXPOSED_2:
                    ++exposed;
                    break;
                case INFECTIOUS_1:
                case INFECTIOUS_2:
                    ++infectious;
                    break;
                case DIAGNOSED:
                    ++diagnosed;
                    break;
                case RECOVERED_IMMUNE:
                    ++recovered;
                    break;
                case VACCINATED:
                    ++vaccinated;
                    break;
            }
        }
        const double mean_degree =
            degrees_.empty() ? 0.0 : 2.0 * static_cast<double>(edge_count_) / degrees_.size();
        trajectory_.emplace_back(
            snapshot_time, susceptible, exposed, infectious, diagnosed, recovered, vaccinated,
            cumulative_infections_, cumulative_diagnoses_, edge_count_, mean_degree
        );
    }

    double current_susceptibility(int status) const {
        switch (status) {
            case SUSCEPTIBLE:
            case REDUCED:
                return 1.0;
            case SUSCEPTIBLE_POST_INFECTION:
                return 1.0 - settings_.ve_i;
            case SUSCEPTIBLE_POST_VACCINE:
                return 1.0 - settings_.ve;
            default:
                return 0.0;
        }
    }

    void update_infection_weight(int agent) {
        const auto i = static_cast<std::size_t>(agent);
        infection_sampler_.set(i, susceptibility_[i] * neighbour_infectiousness_[i]);
        import_sampler_.set(
            i, susceptibility_[i] * static_cast<double>(degrees_[i])
        );
    }

    void set_status(int agent, int status) {
        const auto i = static_cast<std::size_t>(agent);
        statuses_[i] = status;
        susceptibility_[i] = current_susceptibility(status);
        update_infection_weight(agent);
    }

    void set_infectiousness(int agent, double value) {
        const auto i = static_cast<std::size_t>(agent);
        const double delta = value - infectiousness_[i];
        if (delta == 0.0) {
            return;
        }
        infectiousness_[i] = value;
        for (const int neighbour : adjacency_[i]) {
            const auto j = static_cast<std::size_t>(neighbour);
            neighbour_infectiousness_[j] += delta;
            if (neighbour_infectiousness_[j] < 0.0 &&
                neighbour_infectiousness_[j] > -1e-10) {
                neighbour_infectiousness_[j] = 0.0;
            }
            infection_sampler_.set(
                j, susceptibility_[j] * neighbour_infectiousness_[j]
            );
        }
    }

    void set_lambda_plus(int agent, double value) {
        const auto i = static_cast<std::size_t>(agent);
        const double previous = lambda_plus_current_[i];
        sum_lambda_plus_ += value - lambda_plus_current_[i];
        sum_lambda_plus_squares_ += value * value - previous * previous;
        lambda_plus_current_[i] = value;
        endpoint_sampler_.set(i, value);
    }

    void add_edge(int first, int second, double event_time, bool record_event) {
        if (first == second || has_edge(first, second)) {
            return;
        }
        const auto i = static_cast<std::size_t>(first);
        const auto j = static_cast<std::size_t>(second);
        const std::uint64_t key = edge_key(first, second);
        edges_.insert(key);
        const std::uint64_t generation = ++next_edge_generation_;
        edge_generations_[key] = generation;
        adjacency_[i].push_back(second);
        adjacency_[j].push_back(first);
        ++edge_count_;

        neighbour_infectiousness_[i] += infectiousness_[j];
        neighbour_infectiousness_[j] += infectiousness_[i];
        update_infection_weight(first);
        update_infection_weight(second);

        const double removal_rate = lambda_minus_[i] * lambda_minus_[j];
        if (removal_rate > 0.0) {
            push_event(
                event_time + exponential(removal_rate),
                EDGE_REMOVE,
                first,
                second,
                0,
                generation
            );
        }
        if (record_event && settings_.record_network_events) {
            network_events_.emplace_back(event_time, 1, first, second);
        }
    }

    void remove_edge(int first, int second, double event_time, bool record_event = true) {
        if (!has_edge(first, second)) {
            return;
        }
        const auto i = static_cast<std::size_t>(first);
        const auto j = static_cast<std::size_t>(second);
        const std::uint64_t key = edge_key(first, second);
        edges_.erase(key);
        edge_generations_.erase(key);
        auto& neighbours_i = adjacency_[i];
        auto pos_i = std::find(neighbours_i.begin(), neighbours_i.end(), second);
        if (pos_i != neighbours_i.end()) {
            *pos_i = neighbours_i.back();
            neighbours_i.pop_back();
        }
        auto& neighbours_j = adjacency_[j];
        auto pos_j = std::find(neighbours_j.begin(), neighbours_j.end(), first);
        if (pos_j != neighbours_j.end()) {
            *pos_j = neighbours_j.back();
            neighbours_j.pop_back();
        }
        --edge_count_;

        neighbour_infectiousness_[i] -= infectiousness_[j];
        neighbour_infectiousness_[j] -= infectiousness_[i];
        if (neighbour_infectiousness_[i] < 0.0 &&
            neighbour_infectiousness_[i] > -1e-10) {
            neighbour_infectiousness_[i] = 0.0;
        }
        if (neighbour_infectiousness_[j] < 0.0 &&
            neighbour_infectiousness_[j] > -1e-10) {
            neighbour_infectiousness_[j] = 0.0;
        }
        update_infection_weight(first);
        update_infection_weight(second);
        if (record_event && settings_.record_network_events) {
            network_events_.emplace_back(event_time, -1, first, second);
        }
    }

    int sample_endpoint() {
        if (endpoint_sampler_.total() <= 0.0) {
            return -1;
        }
        return static_cast<int>(endpoint_sampler_.sample(uniform()));
    }

    std::pair<int, int> sample_distinct_endpoints() {
        const int first = sample_endpoint();
        int second = sample_endpoint();
        while (second == first) {
            second = sample_endpoint();
        }
        return {first, second};
    }

    void propose_edge() {
        const auto endpoints = sample_distinct_endpoints();
        const int first = endpoints.first;
        const int second = endpoints.second;
        if (first >= 0 && second >= 0 && !has_edge(first, second)) {
            add_edge(first, second, time_, true);
        }
    }

    void warm_network() {
        if (settings_.network_warmup <= 0.0 || sum_lambda_plus_ <= 0.0) {
            time_ = 0.0;
            return;
        }
        time_ = -settings_.network_warmup;
        while (time_ < 0.0) {
            if (processed_events_ >= static_cast<std::uint64_t>(settings_.max_events)) {
                throw std::runtime_error(
                    "max_events reached during network warm-up; increase the limit"
                );
            }
            const double birth_rate = std::max(
                0.0, 0.5 * (sum_lambda_plus_ * sum_lambda_plus_ -
                            sum_lambda_plus_squares_)
            );
            const double birth_time = birth_rate > 0.0 ? time_ + exponential(birth_rate) : kInfinity;
            const double death_time = events_.empty() ? kInfinity : events_.top().time;
            if (std::min(birth_time, death_time) >= 0.0) {
                break;
            }
            if (birth_time < death_time) {
                time_ = birth_time;
                ++processed_events_;
                const auto endpoints = sample_distinct_endpoints();
                const int first = endpoints.first;
                const int second = endpoints.second;
                if (first >= 0 && second >= 0 && !has_edge(first, second)) {
                    add_edge(first, second, time_, true);
                }
            } else {
                const Event event = events_.top();
                events_.pop();
                time_ = event.time;
                ++processed_events_;
                remove_edge(event.first, event.second, time_);
            }
        }
        time_ = 0.0;
    }

    double sample_recovery_delay(int disease_round) {
        double recovery_delay =
            erlang(5, 1.0 / (5.0 * gamma_ * (disease_round == 2 ? settings_.dpsi : 1.0)));
        if (settings_.long_mpox_prob > 0.0 && uniform() < settings_.long_mpox_prob) {
            const double min_time = settings_.long_mpox_min_days / settings_.days_per_time_unit;
            const double max_time = settings_.long_mpox_max_days / settings_.days_per_time_unit;
            recovery_delay = min_time + (max_time - min_time) * uniform();
        }
        return recovery_delay;
    }

    void schedule_illness(int agent, int infection_id, int disease_round) {
        const double recovery_delay = sample_recovery_delay(disease_round);
        const int recovery_type = disease_round == 2 ? RECOVERY_2 : RECOVERY_1;
        recovery_times_[static_cast<std::size_t>(agent)] = time_ + recovery_delay;
        const auto generation =
            ++diagnosis_generations_[static_cast<std::size_t>(agent)];
        schedule_diagnosis(agent, infection_id, disease_round, generation);
        push_event(time_ + recovery_delay, recovery_type, agent, -1, infection_id);
    }

    void schedule_diagnosis(int agent, int infection_id, int disease_round,
                            std::uint64_t generation) {
        const double rate = disease_round == 2
            ? diagnosis_rate_ * settings_.diag_2nd_factor
            : diagnosis_rate_;
        if (rate <= 0.0) {
            return;
        }
        const double diagnosis_time = time_ + exponential(rate);
        if (diagnosis_time < recovery_times_[static_cast<std::size_t>(agent)]) {
            push_diagnosis_event(
                diagnosis_time,
                disease_round == 2 ? DIAGNOSIS_2 : DIAGNOSIS_1,
                agent, infection_id, generation
            );
        }
    }

    int infection_event_for(int previous_status) const {
        switch (previous_status) {
            case REDUCED:
                return 2;
            case SUSCEPTIBLE_POST_INFECTION:
                return 3;
            case SUSCEPTIBLE_POST_VACCINE:
                return 4;
            default:
                return 1;
        }
    }

    void new_infection(int target, int source, bool imported) {
        const int previous_status = statuses_[static_cast<std::size_t>(target)];
        const bool second = previous_status == SUSCEPTIBLE_POST_INFECTION ||
                            previous_status == SUSCEPTIBLE_POST_VACCINE;
        const int infection_event = infection_event_for(previous_status);
        const int infection_id = next_infection_id_++;
        infection_ids_[static_cast<std::size_t>(target)] = infection_id;
        infection_rounds_[static_cast<std::size_t>(target)] = second ? 2 : 1;
        infection_sources_[static_cast<std::size_t>(target)] = source;
        set_infectiousness(target, 0.0);
        set_status(target, second ? EXPOSED_2 : EXPOSED_1);
        ++cumulative_infections_;
        record(infection_event + (imported ? 100 : 0), target, source, infection_id, time_);
        if (settings_.record_transmissions) {
            transmission_events_.emplace_back(time_, source, target, infection_id);
        }
        push_event(
            time_ + erlang(1, settings_.scale_e),
            second ? INCUBATION_2 : INCUBATION_1,
            target, -1, infection_id
        );
    }

    void transmit() {
        if (infection_sampler_.total() <= 0.0) {
            return;
        }
        const int target = static_cast<int>(infection_sampler_.sample(uniform()));
        const auto& neighbours = adjacency_[static_cast<std::size_t>(target)];
        double total = 0.0;
        for (const int source : neighbours) {
            total += infectiousness_[static_cast<std::size_t>(source)];
        }
        if (total <= 0.0) {
            return;
        }
        double draw = uniform() * total;
        int source = -1;
        for (const int candidate : neighbours) {
            draw -= infectiousness_[static_cast<std::size_t>(candidate)];
            if (draw < 0.0) {
                source = candidate;
                break;
            }
        }
        if (source >= 0) {
            new_infection(target, source, false);
        }
    }

    void import_infection() {
        if (pending_imports_ <= 0 || import_sampler_.total() <= 0.0) {
            return;
        }
        const int target = static_cast<int>(import_sampler_.sample(uniform()));
        --pending_imports_;
        const int previous_status = statuses_[static_cast<std::size_t>(target)];
        const bool second = previous_status == SUSCEPTIBLE_POST_INFECTION ||
                            previous_status == SUSCEPTIBLE_POST_VACCINE;
        const int infection_event = infection_event_for(previous_status);
        const int infection_id = next_infection_id_++;
        infection_ids_[static_cast<std::size_t>(target)] = infection_id;
        infection_rounds_[static_cast<std::size_t>(target)] = second ? 2 : 1;
        infection_sources_[static_cast<std::size_t>(target)] = -1;
        set_status(target, second ? INFECTIOUS_2 : INFECTIOUS_1);
        set_infectiousness(
            target, second ? settings_.infectiousness_2nd_factor : 1.0
        );
        ++cumulative_infections_;
        record(infection_event + 100, target, -1, infection_id, time_);
        if (settings_.record_transmissions) {
            transmission_events_.emplace_back(time_, -1, target, infection_id);
        }

        const double recovery_delay = sample_recovery_delay(second ? 2 : 1);
        const double diagnosis_delay = uniform() * recovery_delay;
        push_event(
            time_ + diagnosis_delay,
            second ? DIAGNOSIS_2 : DIAGNOSIS_1,
            target, -1, infection_id
        );
        push_event(time_ + recovery_delay, RECOVERY_D, target, -1, infection_id);
    }

    void initialize_epidemic() {
        std::vector<int> eligible;
        eligible.reserve(degrees_.size());
        for (std::size_t i = 0; i < degrees_.size(); ++i) {
            const bool is_eligible = seed_degrees_.empty()
                ? degrees_[i] > 0.0
                : seed_degrees_[i] > settings_.initial_seed_min_degree;
            if (is_eligible) {
                eligible.push_back(static_cast<int>(i));
            }
        }
        const int initial_count = settings_.initial_infections;
        if (initial_count > static_cast<int>(eligible.size())) {
            throw std::invalid_argument(
                "I0 exceeds the count of agents above initial_seed_min_degree"
            );
        }
        for (int i = 0; i < initial_count; ++i) {
            const std::size_t chosen =
                static_cast<std::size_t>(uniform() * static_cast<double>(eligible.size() - i));
            std::swap(eligible[chosen], eligible[eligible.size() - 1 - i]);
        }
        const int exposed_count = (initial_count + 1) / 2;
        for (int order = 0; order < initial_count; ++order) {
            const int agent = eligible[eligible.size() - 1 - order];
            const int infection_id = next_infection_id_++;
            infection_ids_[static_cast<std::size_t>(agent)] = infection_id;
            infection_rounds_[static_cast<std::size_t>(agent)] = 1;
            infection_sources_[static_cast<std::size_t>(agent)] = -1;
            ++cumulative_infections_;
            record(1, agent, -1, infection_id, 0.0);
            if (order < exposed_count) {
                set_status(agent, EXPOSED_1);
                push_event(erlang(1, settings_.scale_e), INCUBATION_1, agent, -1, infection_id);
            } else {
                set_status(agent, INFECTIOUS_1);
                set_infectiousness(agent, 1.0);
                record(6, agent, -1, infection_id, 0.0);
                schedule_illness(agent, infection_id, 1);
            }
        }

        if (settings_.return_rate > 0.0) {
            for (std::size_t i = 0; i < degrees_.size(); ++i) {
                if (behaviour_reduced_current_[i]) {
                    push_event(
                        10.0 + exponential(settings_.return_rate),
                        BEHAVIOUR_RETURN, static_cast<int>(i)
                    );
                }
            }
        }
    }

    void schedule_calendars() {
        vaccination_eligible_.clear();
        vaccination_eligible_.reserve(degrees_.size());
        for (std::size_t i = 0; i < statuses_.size(); ++i) {
            if (statuses_[i] == SUSCEPTIBLE || statuses_[i] == REDUCED) {
                vaccination_eligible_.push_back(static_cast<int>(i));
            }
        }
        const bool has_parameter_change = settings_.parameter_change_time >= 0.0;
        const std::size_t first_deferred_week = has_parameter_change
            ? static_cast<std::size_t>(settings_.parameter_change_time)
            : std::max(vaccination_first_.size(), imports_timeline_.size());
        const std::size_t calendar_weeks =
            std::max(vaccination_first_.size(), imports_timeline_.size());
        if (!has_parameter_change) {
            for (std::size_t week = 0; week < vaccination_first_.size(); ++week) {
                schedule_vaccinations(week);
            }
            for (std::size_t week = 0; week < imports_timeline_.size(); ++week) {
                schedule_imports(week);
            }
        } else {
            for (std::size_t week = 0;
                 week < std::min(first_deferred_week, calendar_weeks); ++week) {
                schedule_vaccinations(week);
            }
            for (std::size_t week = 0;
                 week < std::min(first_deferred_week, calendar_weeks); ++week) {
                schedule_imports(week);
            }
        }
        if (has_parameter_change) {
            push_event(settings_.parameter_change_time, PARAMETER_CHANGE);
            for (std::size_t week = first_deferred_week; week < calendar_weeks; ++week) {
                push_event(static_cast<double>(week), CALENDAR_WEEK, static_cast<int>(week));
            }
        }
        for (int week = 1; static_cast<double>(week) <= end_time_; ++week) {
            push_event(static_cast<double>(week), SNAPSHOT);
        }
    }

    void schedule_vaccinations(std::size_t week) {
        int first_doses =
            week < vaccination_first_.size() ? vaccination_first_[week] : 0;
        while (first_doses-- > 0 && !vaccination_eligible_.empty()) {
            const std::size_t index = static_cast<std::size_t>(
                uniform() * static_cast<double>(vaccination_eligible_.size())
            );
            const int agent = vaccination_eligible_[index];
            vaccination_eligible_[index] = vaccination_eligible_.back();
            vaccination_eligible_.pop_back();
            const int type =
                statuses_[static_cast<std::size_t>(agent)] == REDUCED
                    ? VACCINATION_1_R : VACCINATION_1_S;
            push_event(static_cast<double>(week) + uniform(), type, agent, -1, -1);
        }
    }

    void schedule_imports(std::size_t week) {
        const int imports =
            week < imports_timeline_.size() ? imports_timeline_[week] : 0;
        for (int count = 0; count < imports; ++count) {
            push_event(
                static_cast<double>(week) + 0.05 * uniform(), IMPORT, -1, -1, 0
            );
        }
    }

    void vaccinate(int agent, int dose_event, int infection_id) {
        const int status = statuses_[static_cast<std::size_t>(agent)];
        if ((dose_event == 13 && status != SUSCEPTIBLE) ||
            (dose_event == 14 && status != REDUCED) ||
            (dose_event == 15 && status != VACCINATED)) {
            record(dose_event + 100, agent, -1, infection_id, time_);
            return;
        }
        set_status(agent, VACCINATED);
        behaviour_reduced_current_[static_cast<std::size_t>(agent)] = false;
        isolated_[static_cast<std::size_t>(agent)] = false;
        set_lambda_plus(agent, lambda_plus_base_[static_cast<std::size_t>(agent)]);
        if (!ever_immunized_[static_cast<std::size_t>(agent)]) {
            ever_immunized_[static_cast<std::size_t>(agent)] = true;
            ++total_immunized_;
        }

        if (dose_event == 13 || dose_event == 14) {
            const std::size_t start =
                static_cast<std::size_t>(std::floor(time_)) + 2;
            std::size_t second_dose_weeks = vaccination_second_.size();
            if (settings_.parameter_change_time >= 0.0 &&
                time_ < settings_.parameter_change_time) {
                second_dose_weeks = std::min(
                    second_dose_weeks,
                    static_cast<std::size_t>(settings_.parameter_change_time)
                );
            }
            const std::size_t end =
                std::min(start + 2, second_dose_weeks == 0
                                         ? std::size_t(0)
                                         : second_dose_weeks - 1);
            bool scheduled_second = false;
            if (start < second_dose_weeks) {
                for (std::size_t week = start; week <= end; ++week) {
                    if (vaccination_second_[week] > 0) {
                        --vaccination_second_[week];
                        push_event(
                            static_cast<double>(week) + uniform(),
                            VACCINATION_2, agent, -1, infection_id
                        );
                        scheduled_second = true;
                        break;
                    }
                }
            }
            if (!scheduled_second) {
                push_event(
                    time_ + sample_waning(vaccine_waning_1_),
                    WANING_VACCINE, agent, -1, infection_id
                );
            }
        } else {
            push_event(
                time_ + sample_waning(vaccine_waning_2_),
                WANING_VACCINE, agent, -1, infection_id
            );
        }
        record(dose_event, agent, -1, infection_id, time_);
    }

    void process_diagnosis(int agent, int infection_id, int disease_round) {
        if (infection_ids_[static_cast<std::size_t>(agent)] != infection_id ||
            (statuses_[static_cast<std::size_t>(agent)] != INFECTIOUS_1 &&
             statuses_[static_cast<std::size_t>(agent)] != INFECTIOUS_2)) {
            return;
        }
        set_infectiousness(agent, 0.0);
        set_status(agent, DIAGNOSED);
        isolated_[static_cast<std::size_t>(agent)] = true;
        behaviour_reduced_current_[static_cast<std::size_t>(agent)] = true;
        set_lambda_plus(
            agent, lambda_plus_base_[static_cast<std::size_t>(agent)] *
                       settings_.diagnosis_behaviour_factor
        );
        auto& neighbours = adjacency_[static_cast<std::size_t>(agent)];
        while (!neighbours.empty()) {
            remove_edge(agent, neighbours.back(), time_);
        }
        ++cumulative_diagnoses_;
        record(disease_round == 2 ? 12 : 8, agent, -1, infection_id, time_);
    }

    void process_recovery(int agent, int infection_id) {
        const int status = statuses_[static_cast<std::size_t>(agent)];
        if (infection_ids_[static_cast<std::size_t>(agent)] != infection_id ||
            (status != INFECTIOUS_1 && status != INFECTIOUS_2 && status != DIAGNOSED)) {
            return;
        }
        const bool was_diagnosed = status == DIAGNOSED;
        const int disease_round = infection_rounds_[static_cast<std::size_t>(agent)];
        set_infectiousness(agent, 0.0);
        set_status(agent, RECOVERED_IMMUNE);
        if (was_diagnosed || behaviour_reduced_current_[static_cast<std::size_t>(agent)]) {
            set_lambda_plus(agent, lambda_plus_base_[static_cast<std::size_t>(agent)]);
            behaviour_reduced_current_[static_cast<std::size_t>(agent)] = false;
            isolated_[static_cast<std::size_t>(agent)] = false;
        }
        if (!ever_immunized_[static_cast<std::size_t>(agent)]) {
            ever_immunized_[static_cast<std::size_t>(agent)] = true;
            ++total_immunized_;
        }
        const int event_id = was_diagnosed ? 9 : (disease_round == 2 ? 11 : 7);
        record(event_id, agent, -1, infection_id, time_);
        push_event(
            time_ + sample_waning(infection_waning_),
            WANING_INFECTION, agent, -1, infection_id
        );
    }

    void process_event(const Event& event) {
        if (event.type == EDGE_REMOVE) {
            const auto generation =
                edge_generations_.find(edge_key(event.first, event.second));
            if (generation != edge_generations_.end() &&
                generation->second == event.edge_generation) {
                remove_edge(event.first, event.second, time_);
            }
            return;
        }
        if (event.type == SNAPSHOT) {
            save_snapshot(time_);
            return;
        }
        if (event.type == IMPORT) {
            ++pending_imports_;
            record(18, -1, -1, 0, time_);
            return;
        }
        if (event.type == PARAMETER_CHANGE) {
            const double previous_diagnosis_rate = diagnosis_rate_;
            const double previous_diag_2nd_factor = settings_.diag_2nd_factor;
            const double previous_infectiousness_2nd_factor =
                settings_.infectiousness_2nd_factor;
            if (settings_.has_post_seed) {
                rng_.seed(settings_.post_seed);
            }
            if (settings_.has_post_beta) {
                beta_ = settings_.post_beta;
            }
            if (settings_.has_post_diagnosis_rate) {
                diagnosis_rate_ = settings_.post_diagnosis_rate;
            }
            if (settings_.has_post_dpsi) {
                settings_.dpsi = settings_.post_dpsi;
            }
            if (settings_.has_post_infectiousness_2nd_factor) {
                settings_.infectiousness_2nd_factor =
                    settings_.post_infectiousness_2nd_factor;
            }
            if (settings_.has_post_long_mpox_prob) {
                settings_.long_mpox_prob = settings_.post_long_mpox_prob;
            }
            if (settings_.has_post_diag_2nd_factor) {
                settings_.diag_2nd_factor = settings_.post_diag_2nd_factor;
            }
            if (previous_infectiousness_2nd_factor !=
                settings_.infectiousness_2nd_factor) {
                for (std::size_t agent = 0; agent < statuses_.size(); ++agent) {
                    if (statuses_[agent] == INFECTIOUS_2) {
                        set_infectiousness(
                            static_cast<int>(agent),
                            settings_.infectiousness_2nd_factor
                        );
                    }
                }
            }
            const bool first_diagnosis_rate_changed =
                previous_diagnosis_rate != diagnosis_rate_;
            const bool second_diagnosis_rate_changed =
                previous_diagnosis_rate * previous_diag_2nd_factor !=
                diagnosis_rate_ * settings_.diag_2nd_factor;
            if (first_diagnosis_rate_changed || second_diagnosis_rate_changed) {
                for (std::size_t agent = 0; agent < statuses_.size(); ++agent) {
                    const bool first = statuses_[agent] == INFECTIOUS_1;
                    const bool second = statuses_[agent] == INFECTIOUS_2;
                    if ((first && first_diagnosis_rate_changed) ||
                        (second && second_diagnosis_rate_changed)) {
                        const auto generation =
                            ++diagnosis_generations_[agent];
                        schedule_diagnosis(
                            static_cast<int>(agent), infection_ids_[agent],
                            infection_rounds_[agent], generation
                        );
                    }
                }
            }
            return;
        }
        if (event.type == CALENDAR_WEEK) {
            const auto week = static_cast<std::size_t>(event.first);
            schedule_vaccinations(week);
            schedule_imports(week);
            return;
        }
        if (event.first < 0 || static_cast<std::size_t>(event.first) >= statuses_.size()) {
            return;
        }
        const int agent = event.first;
        const auto index = static_cast<std::size_t>(agent);
        switch (event.type) {
            case INCUBATION_1:
            case INCUBATION_2: {
                const bool second = event.type == INCUBATION_2;
                const int expected = second ? EXPOSED_2 : EXPOSED_1;
                if (statuses_[index] != expected ||
                    infection_ids_[index] != event.infection_id) {
                    return;
                }
                set_status(agent, second ? INFECTIOUS_2 : INFECTIOUS_1);
                set_infectiousness(
                    agent, second ? settings_.infectiousness_2nd_factor : 1.0
                );
                record(second ? 10 : 6, agent, -1, event.infection_id, time_);
                schedule_illness(agent, event.infection_id, second ? 2 : 1);
                return;
            }
            case DIAGNOSIS_1:
                if (event.diagnosis_generation != diagnosis_generations_[index]) {
                    return;
                }
                process_diagnosis(agent, event.infection_id, 1);
                return;
            case DIAGNOSIS_2:
                if (event.diagnosis_generation != diagnosis_generations_[index]) {
                    return;
                }
                process_diagnosis(agent, event.infection_id, 2);
                return;
            case RECOVERY_1:
            case RECOVERY_D:
            case RECOVERY_2:
                process_recovery(agent, event.infection_id);
                return;
            case WANING_INFECTION:
                if (statuses_[index] == RECOVERED_IMMUNE &&
                    infection_ids_[index] == event.infection_id) {
                    set_status(agent, SUSCEPTIBLE_POST_INFECTION);
                    record(16, agent, -1, event.infection_id, time_);
                }
                return;
            case WANING_VACCINE:
                if (statuses_[index] == VACCINATED) {
                    set_status(agent, SUSCEPTIBLE_POST_VACCINE);
                    record(17, agent, -1, event.infection_id, time_);
                }
                return;
            case VACCINATION_1_S:
                vaccinate(agent, 13, event.infection_id);
                return;
            case VACCINATION_1_R:
                vaccinate(agent, 14, event.infection_id);
                return;
            case VACCINATION_2:
                if (event.first >= 0) {
                    vaccinate(agent, 15, event.infection_id);
                }
                return;
            case BEHAVIOUR_RETURN:
                if (statuses_[index] == REDUCED &&
                    behaviour_reduced_current_[index] && !isolated_[index]) {
                    set_status(agent, SUSCEPTIBLE);
                    behaviour_reduced_current_[index] = false;
                    set_lambda_plus(agent, lambda_plus_base_[index]);
                    record(5, agent, -1, 0, time_);
                }
                return;
            default:
                return;
        }
    }
};

py::dict simulate(
    std::vector<double> degrees,
    std::vector<double> lambda_plus,
    std::vector<double> lambda_minus,
    std::vector<int> behaviour_reduced,
    std::vector<int> vaccination_first,
    std::vector<int> vaccination_second,
    std::vector<int> imports,
    py::dict parameters,
    double beta,
    double gamma,
    double diagnosis_rate,
    double end_time,
    std::uint64_t seed,
    std::vector<double> seed_degrees
) {
    Simulator simulator(
        std::move(degrees), std::move(lambda_plus), std::move(lambda_minus),
        std::move(behaviour_reduced), std::move(vaccination_first),
        std::move(vaccination_second), std::move(imports), parameters, beta,
        gamma, diagnosis_rate, end_time, seed, std::move(seed_degrees)
    );
    return simulator.run();
}

}  // namespace

PYBIND11_MODULE(_engine, module) {
    module.doc() = "Exact event-driven explicit temporal-network mpox simulator";
    module.def(
        "simulate", &simulate,
        py::arg("degrees"), py::arg("lambda_plus"), py::arg("lambda_minus"),
        py::arg("behaviour_reduced"), py::arg("vaccination_first"),
        py::arg("vaccination_second"), py::arg("imports"), py::arg("parameters"),
        py::arg("beta"), py::arg("gamma"), py::arg("diagnosis_rate"),
        py::arg("end_time"), py::arg("seed"),
        py::arg("seed_degrees") = std::vector<double>{}
    );
}
