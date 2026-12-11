// SPDX-License-Identifier: LGPL-3.0-or-later
#include "PvzRlV17Render.h"
#include <unordered_set>

namespace
{
const char* V17Command(LawnApp& app, const std::string& operation, std::istringstream& input)
{
    if ((!PvzRl::V8::PresetEnabled() && !PvzRl::research) ||
        PvzRl::mode != "hidden-draw" || !app.mBoard || !app.mGLInterface)
        return "V17 sampling requires an isolated hidden-draw instance";
    auto& board = *app.mBoard;
    if (operation == "v17_capture")
    {
        unsigned id;
        std::string kind;
        if (!(input >> kind >> id) || (kind != "zombie" && kind != "plant"))
            return "V17 capture requires an object type and ID";
        struct ClearMask
        {
            ~ClearMask() { PvzRl::V17::hiddenZombie = PvzRl::V17::hiddenPlant = 0; }
        } mask;
        if (kind == "zombie") PvzRl::V17::hiddenZombie = id;
        if (kind == "plant") PvzRl::V17::hiddenPlant = id;
        app.mWidgetManager->MarkAllDirty();
        app.mWidgetManager->DrawScreen();
        return app.mGLInterface->CaptureV9() ? nullptr : "V17 framebuffer readback failed";
    }
    if (!PvzRl::V8::PresetEnabled() || !PoolCanAct(board))
        return "V17 spawn setup requires an active Pool Endless preset instance";
    if (operation == "v17_clear")
    {
        for (auto* zombie : board.mZombies)
            if (!zombie->mDead) zombie->DieNoLoot();
        return nullptr;
    }
    if (operation != "v17_spawn") return "Unknown V17 sampling operation";
    int kind, row, x;
    if (!(input >> kind >> row >> x) || row < 0 || row >= 6 || x < 60 || x > 950 ||
        !((kind >= ZOMBIE_NORMAL && kind <= ZOMBIE_POGO) ||
          (kind >= ZOMBIE_BUNGEE && kind <= ZOMBIE_IMP) || kind == ZOMBIE_REDEYE_GARGANTUAR))
        return "Illegal Pool Endless sample spawn";
    std::unordered_set<unsigned> existing;
    for (auto* zombie : board.mZombies) existing.insert(board.mZombies.DataArrayGetID(zombie));
    auto* spawned = board.AddZombieInRow(static_cast<ZombieType>(kind), row, Zombie::ZOMBIE_WAVE_DEBUG);
    if (!spawned) return "Zombie sampling buffer is full";
    if (kind != ZOMBIE_BUNGEE)
    {
        const float offset = float(x) - spawned->mPosX;
        for (auto* zombie : board.mZombies)
            if (!existing.contains(board.mZombies.DataArrayGetID(zombie)))
            {
                zombie->mPosX += offset;
                zombie->mX = static_cast<int>(zombie->mPosX);
            }
    }
    return nullptr;
}
}
