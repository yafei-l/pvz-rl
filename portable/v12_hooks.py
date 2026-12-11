"""Add a six-actor limit for native ladder fixtures on a dedicated preset board."""


def install(source, patch):
    patch("PvzRlBridge.inc", [
        ('    else if (operation == "v8_preset")', '''    else if (operation == "v12_supply_ladder")
    {
        static int supplied = 0;
        int row, x;
        const bool isolatedLab = PvzRl::ResearchEnabled() && PvzRl::research;
        if ((!PvzRl::V8::PresetEnabled() && !isolatedLab) || !app.mBoard || !PoolCanAct(*app.mBoard) ||
            (!isolatedLab && app.mBoard->GetSurvivalFlagsCompleted() != 0) || supplied >= 6 ||
            !(command >> row >> x) || (row != 0 && row != 1 && row != 4 && row != 5) ||
            x < 300 || x > 950)
            return "V12 ladder supply requires an isolated first-segment land fixture";
        auto* zombie = app.mBoard->AddZombieInRow(ZOMBIE_LADDER, row, Zombie::ZOMBIE_WAVE_DEBUG);
        if (!zombie)
            return "Could not supply the native ladder actor";
        zombie->mPosX = x;
        zombie->mX = x;
        ++supplied;
    }
    else if (operation == "v8_preset")'''),
    ], None)
