"""Expose current actor state and stop V14 combat batches on native events."""


def install(patch):
    patch("PvzRlPool.inc", [
        (r'    out << "],\"plant_details\":[";', r'''    out << "],\"cob_blast_y\":[";
    for (int row = 0; row < MAX_GRID_SIZE_Y; ++row)
        out << (row ? "," : "") << board.GridToPixelY(0, row) + 40;
    out << "],\"plant_details\":[";'''),
        (r'            << ",\"asleep\":" << JsonBool(plant->mIsAsleep)',
         r'''            << ",\"plant_bounds\":[" << plant->GetPlantRect().mX << ','
            << plant->GetPlantRect().mWidth << ']'
            << ",\"kelp_target\":" << (plant->mSeedType == SEED_TANGLEKELP
                ? static_cast<unsigned int>(plant->mTargetZombieID) : 0)
            << ",\"shooting_ticks\":" << plant->mShootingCounter
            << ",\"asleep\":" << JsonBool(plant->mIsAsleep)'''),
        ('        const auto hitbox = zombie->GetZombieRect();', '''        const auto hitbox = zombie->GetZombieRect();
        const bool dolphinMotion = zombie->mZombiePhase == ZombiePhase::PHASE_DOLPHIN_INTO_POOL ||
            zombie->mZombiePhase == ZombiePhase::PHASE_DOLPHIN_IN_JUMP;
        const auto* motion = dolphinMotion ? board.mApp->ReanimationTryToGet(zombie->mBodyReanimID) : nullptr;
        const int motionTicks = motion && motion->mAnimRate > 0 && motion->mLoopCount == 0
            ? static_cast<int>(std::ceil(
                (1.0f - motion->mAnimTime) * motion->mFrameCount / (SECONDS_PER_UPDATE * motion->mAnimRate)))
            : 0;'''),
        (r'            << ",\"velocity_x\":" << zombie->mVelX',
         r'''            << ",\"velocity_x\":" << zombie->mVelX
            << ",\"motion_ticks\":" << motionTicks
            << ",\"kelp_targetable\":" << JsonBool(zombie->mHasHead && zombie->mInPool && zombie->EffectedByDamage(5U))
            << ",\"attack_bounds\":[" << zombie->GetZombieAttackRect().mX << ','
            << zombie->GetZombieAttackRect().mWidth << ']'
            << ",\"not_walking\":" << JsonBool(zombie->ZombieNotWalking())
            << ",\"backwards\":" << JsonBool(zombie->IsWalkingBackwards())
            << ",\"phase_ticks\":" << zombie->mPhaseCounter'''),
        (r'            << ",\"guard_ticks\":" << board.mCobCannonCursorDelayCounter <<',
         r'''            << ",\"x\":" << board.mCobCannonMouseX << ",\"y\":" << board.mCobCannonMouseY
            << ",\"guard_ticks\":" << board.mCobCannonCursorDelayCounter <<'''),
    ], "PvzpLib/Reanimator.h")
    patch("PvzRlV8Events.h", [
        ('inline unsigned dropped = 0;', 'inline unsigned dropped = 0;\ninline std::uint64_t defenseEvents = 0;'),
        ('    if (!detailed)\n', '''    const std::string_view defense(kind);
    const bool keyDamage = defense == "plant_damage" && before > after &&
        (after <= 0 || before / 100 != after / 100) &&
        (type == 47 || type == 30 || type == 42 || type == 44 || type == 45);
    if (defense == "cob_impact" || defense == "activation" || defense == "wave_spawn" ||
        defense == "plant_loss" || defense == "ladder_started" || keyDamage)
        ++defenseEvents;
    if (!detailed)
'''),
        ('category == "plant_damage" && type != 30', 'category == "plant_damage" && type != 30 && !keyDamage'),
    ], None)
    patch("PvzRlBridge.inc", [
        ('bool ui, const auto& tick)\n', 'bool ui, const auto& tick, bool defense = false)\n'),
        ('    const auto first = PvzRl::battleFrames;',
         '    const auto first = PvzRl::battleFrames;\n    const auto events = PvzRl::V8::defenseEvents;'),
        ('        if ((ui ? result.updates : result.frames) == count)',
         '''        if ((ui ? result.updates : result.frames) == count ||
            (defense && result.frames != 0 && PvzRl::V8::defenseEvents != events))'''),
        ('operation == "advance" || operation == "advance_ui"', 'operation == "advance" || operation == "advance_defense" || operation == "advance_ui"'),
        ('operation == "advance_ui", tick);', 'operation == "advance_ui", tick, operation == "advance_defense");'),
    ], None)
