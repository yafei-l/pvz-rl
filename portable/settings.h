// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace PvzRl
{
inline const std::string_view mode = []() -> std::string_view {
    const auto* value = std::getenv("PVZ_RL_CONTROLLED_V3");
    return value ? value : "";
}();

inline bool Controlled() { return !mode.empty(); }
inline bool Hidden() { return Controlled() && mode != "visible"; }
inline bool studioDraw = true;
inline bool Draw() { return !Controlled() || (studioDraw && (mode == "visible" || mode == "hidden-draw")); }
inline bool Studio()
{
    static const bool enabled = Controlled() && std::getenv("PVZ_RL_STUDIO");
    return enabled;
}

struct PointerEvent
{
    const char* kind;
    int x;
    int y;
    int button;
};

inline bool studioManual = false;
inline auto& StudioEvents()
{
    static std::vector<PointerEvent> events;
    return events;
}

inline void RecordStudioPointer(const char* kind, int x, int y, int button = 0)
{
    auto& events = StudioEvents();
    const PointerEvent event{kind, x, y, button};
    if (button == 0 && !events.empty() && events.back().button == 0)
        events.back() = event;
    else
        events.push_back(event);
}

inline std::uint64_t battleFrames = 0;
inline bool confirmSeedWarnings = false;
inline bool ResearchEnabled() { return Hidden() && !Studio() && std::getenv("PVZ_RL_MECHANISM_V3"); }
struct MechanismCounters
{
    std::uint64_t damage = 0, income = 0, spent = 0, produced = 0, biteDamage = 0;
    std::unordered_set<unsigned int> eliminated;
};
inline bool research = false;
inline MechanismCounters measured;
}
