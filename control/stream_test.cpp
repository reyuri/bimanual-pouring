// g++ -std=c++17 -O2 -Wall -Wextra -o stream_test control/stream_test.cpp && ./stream_test
#include "stream_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

using Arm = stream::Vec<7>;
using stream::Path;
using stream::Streamer;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

Arm all(double x) {
    Arm q;
    q.fill(x);
    return q;
}

Path<7> line(double from, double to, double seconds) { return Path<7>({0.0, seconds}, {all(from), all(to)}); }

struct Trace {
    double max_step = 0, max_speed = 0, max_accel = 0;
};

// Replan while moving: the new path starts 0.05 rad away from the old one.
Trace replan(double jitter_ms) {
    Streamer<7> arm(all(0));
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> noise(-jitter_ms / 1000, jitter_ms / 1000);
    arm.splice(line(0, 0.5, 2.0), 0.0);
    Trace out;
    double now = 0, v = 0, q = 0;
    bool swapped = false;
    while (now < 5.0) {
        const double dt = 0.010 + noise(rng);
        now += dt;
        if (!swapped && now > 1.0) {
            arm.splice(line(0.30, 0.45, 1.0), now);
            swapped = true;
        }
        const auto& c = arm.step(now, dt);
        out.max_step = std::max(out.max_step, std::abs(c.q[4] - q));
        out.max_speed = std::max(out.max_speed, std::abs(c.v[4]));
        out.max_accel = std::max(out.max_accel, std::abs(c.v[4] - v) / std::clamp(dt, 0.001, 0.015));
        q = c.q[4];
        v = c.v[4];
    }
    check(std::abs(q - 0.45) < 1e-3, "command settles on the new goal");
    return out;
}

void feed_forward_matches_position() {
    Streamer<7> arm(all(0));
    arm.splice(line(0, 1, 5), 0.0);
    arm.splice(line(0.3, 0.6, 2), 1.0);
    for (double t = 1.005; t < 1.115; t += 0.01) {
        const double h = 1e-6;
        const double numeric = (arm.reference(t + h).q[0] - arm.reference(t - h).q[0]) / (2 * h);
        check(std::abs(numeric - arm.reference(t).v[0]) < 1e-5, "blended velocity is the derivative of blended position");
    }
}

// A 6 s pour with a watchdog fixed at 1.8 s stops part-way with the cup tilted.
double pour(double grace, double min_hold) {
    stream::Limits limits;
    limits.grace = grace;
    limits.min_hold = min_hold;
    Streamer<7> arm(all(0), limits);
    arm.splice(line(0, 1.5, 6.0), 0.0);
    for (int i = 1; i <= 800; ++i) arm.step(i * 0.01, 0.01);
    return arm.command().q[4];
}

void lost_planner_brakes() {
    Streamer<7> arm(all(0));
    arm.splice(line(0, 0.3, 1.0), 0.0);
    for (int i = 1; i <= 400; ++i) arm.step(i * 0.01, 0.01);
    check(arm.expired(4.0) && std::abs(arm.command().v[0]) < 1e-9, "arm holds after the planner goes silent");
}

template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    const Trace steady = replan(0), jitter = replan(4);
    for (const Trace& t : {steady, jitter}) {
        check(t.max_speed <= 0.34 + 1e-9, "velocity limit");
        check(t.max_accel <= 2.2 + 1e-6, "acceleration limit");
        check(t.max_step <= 0.34 * 0.015 + 1e-9, "step limit");
    }
    feed_forward_matches_position();
    const double adaptive = pour(1.5, 1.8), fixed = pour(-100, 1.8);
    check(std::abs(adaptive - 1.5) < 1e-3, "adaptive watchdog completes the pour");
    check(fixed < 0.6, "fixed watchdog reproduces the freeze");
    lost_planner_brakes();
    check(throws([] { line(0, 1, 0); }), "zero-length path rejected");
    check(throws([] { line(0, NAN, 1); }), "non-finite path rejected");
    std::printf("hard switch step   0.0500 rad\nstreamed max step  %.4f rad\nwith 4 ms jitter   %.4f rad\n", steady.max_step, jitter.max_step);
    std::printf("pour, fixed 1.8 s watchdog   stops at %.2f of 1.50 rad\npour, path-aware watchdog    reaches %.2f rad\n", fixed, adaptive);
}
