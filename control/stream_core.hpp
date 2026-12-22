// Streaming joint reference for a 100 Hz position-controlled arm. C++17, no dependencies.
//
// A planner or policy delivers timed paths at an irregular rate. The streamer keeps one
// continuous session: it cross-fades to each new path, tracks it with feed-forward plus
// proportional correction, and limits velocity and acceleration before every command.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stream {

constexpr double kPi = 3.14159265358979323846;

template <std::size_t N>
using Vec = std::array<double, N>;

struct Limits {
    double velocity = 0.34;      // rad/s
    double acceleration = 2.2;   // rad/s^2
    double gain = 8.0;           // 1/s, pulls the command back onto the path
    double min_hold = 1.8;       // s, watchdog floor
    double grace = 1.5;          // s, allowed silence after a path has finished
};

template <std::size_t N>
struct Sample {
    Vec<N> q{};
    Vec<N> v{};
};

// Piecewise-linear timed path. Holds its last point after the end.
template <std::size_t N>
class Path {
public:
    Path(std::vector<double> time, std::vector<Vec<N>> points)
        : time_(std::move(time)), points_(std::move(points)) {
        if (time_.size() < 2 || time_.size() != points_.size() || time_.front() != 0.0)
            throw std::invalid_argument("path needs two or more points starting at t=0");
        for (std::size_t i = 0; i < time_.size(); ++i) {
            if (!std::isfinite(time_[i]) || (i && time_[i] <= time_[i - 1]))
                throw std::invalid_argument("path time must increase");
            for (double x : points_[i])
                if (!std::isfinite(x)) throw std::invalid_argument("non-finite joint target");
        }
    }

    double duration() const { return time_.back(); }

    Sample<N> at(double t) const {
        Sample<N> s;
        if (t >= duration()) {
            s.q = points_.back();
            return s;
        }
        t = std::max(t, 0.0);
        const auto next = std::upper_bound(time_.begin(), time_.end(), t);
        const std::size_t b = static_cast<std::size_t>(next - time_.begin()), a = b - 1;
        const double span = time_[b] - time_[a], u = (t - time_[a]) / span;
        for (std::size_t j = 0; j < N; ++j) {
            s.v[j] = (points_[b][j] - points_[a][j]) / span;
            s.q[j] = points_[a][j] + u * (points_[b][j] - points_[a][j]);
        }
        return s;
    }

private:
    std::vector<double> time_;
    std::vector<Vec<N>> points_;
};

template <std::size_t N>
class Streamer {
public:
    explicit Streamer(const Vec<N>& start, Limits limits = {}) : limits_(limits) { command_.q = start; }

    // Fade from the active path to `next` over `blend` seconds. Both keep their own clock.
    void splice(Path<N> next, double now, double blend = 0.120) {
        if (blend <= 0.0) throw std::invalid_argument("blend must be positive");
        previous_ = std::move(active_);
        previous_start_ = start_;
        active_ = std::move(next);
        start_ = now;
        blend_ = blend;
    }

    // Reference with a raised-cosine weight. The derivative keeps the w'(new - old) term,
    // otherwise the feed-forward velocity disagrees with the blended position mid-fade.
    Sample<N> reference(double now) const {
        Sample<N> r = active_->at(now - start_);
        const double u = (now - start_) / blend_;
        if (!previous_ || u >= 1.0) return r;
        const Sample<N> old = previous_->at(now - previous_start_);
        const double w = 0.5 * (1.0 - std::cos(kPi * std::max(u, 0.0)));
        const double dw = 0.5 * kPi / blend_ * std::sin(kPi * std::max(u, 0.0));
        for (std::size_t j = 0; j < N; ++j) {
            const double gap = r.q[j] - old.q[j];
            r.v[j] = (1.0 - w) * old.v[j] + w * r.v[j] + dw * gap;
            r.q[j] = old.q[j] + w * gap;
        }
        return r;
    }

    // The deadline follows the path length. A fixed limit would freeze a long, valid path.
    bool expired(double now) const {
        return !active_ || now - start_ > std::max(limits_.min_hold, active_->duration() + limits_.grace);
    }

    // One control tick. After the watchdog expires the arm decelerates and holds.
    const Sample<N>& step(double now, double dt) {
        dt = std::clamp(dt, 0.001, 0.015);  // one late callback must not cause a large step
        const bool brake = expired(now);
        const Sample<N> ref = brake ? command_ : reference(now);
        for (std::size_t j = 0; j < N; ++j) {
            const double wanted = brake ? 0.0 : ref.v[j] + limits_.gain * (ref.q[j] - command_.q[j]);
            const double capped = std::clamp(wanted, -limits_.velocity, limits_.velocity);
            const double dv = limits_.acceleration * dt;
            command_.v[j] += std::clamp(capped - command_.v[j], -dv, dv);
            command_.q[j] += command_.v[j] * dt;
        }
        return command_;
    }

    const Sample<N>& command() const { return command_; }

private:
    Limits limits_;
    Sample<N> command_;
    std::optional<Path<N>> active_, previous_;
    double start_ = 0.0, previous_start_ = 0.0, blend_ = 0.120;
};

}  // namespace stream
