"""Add V11 observation and native pixel targeting to the diagnostic build."""


def install(source, patch):
    def add(anchor, code):
        return anchor, f"{anchor}\n{code}"

    patch("PvzRlPool.inc", [
        (r'    out << "],\"plant_details\":[";', r'''    out << "],\"ladders\":[";
    const char* ladderSep = "";
    for (auto* item : board.mGridItems)
    {
        if (item->mDead || item->mGridItemType != GRIDITEM_LADDER) continue;
        out << ladderSep << '[' << item->mGridY << ',' << item->mGridX << ']';
        ladderSep = ",";
    }
    out << "],\"plant_details\":[";'''),
        add(r'            << ",\"phase\":" << zombie->mZombiePhase << ",\"wave\":" << zombie->mFromWave',
            r'''            << ",\"ladder_carrying\":" << JsonBool(zombie->mZombiePhase == ZombiePhase::PHASE_LADDER_CARRYING)
            << ",\"ladder_placing\":" << JsonBool(zombie->mZombiePhase == ZombiePhase::PHASE_LADDER_PLACING)
            << ",\"climbing_ladder\":" << JsonBool(zombie->mZombieHeight == ZombieHeight::HEIGHT_UP_LADDER)
            << ",\"dancer_turning\":" << JsonBool(zombie->mZombiePhase == ZombiePhase::PHASE_DANCER_SNAPPING_FINGERS)'''),
        ('    else if (operation == "fire_cob")', '''    else if (operation == "fire_cob_pixel")
    {
        int row, x;
        if (!(command >> row >> x) || row < 0 || row >= MAX_GRID_SIZE_Y ||
            x < board.GridToPixelX(0, row) || x >= board.GridToPixelX(8, row) + 80)
            return "Fire expects a target row and an on-lawn pixel x";
        const auto y = PoolCell(board, row, 0).second;
        if (!PoolCanFire(board, x, y))
            return "No aimed cannon or target is within the misclick guard";
        board.MouseDownCobcannonFire(x, y, 1);
    }
    else if (operation == "fire_cob")'''),
    ], "Lawn/GridItem.h")
    patch("PvzRlV8Preset.inc", [
        ("sun != 5000)", "sun != 5000 && sun != 9990)"),
        add("    board.mSunMoney = sun;", '''    std::array<std::pair<int, int>, 54> ladderCells{};
    int ladders = 0;
    if (input >> ladders)
    {
        if (ladders < 0 || ladders > int(ladderCells.size()))
            return "Invalid V11 ladder count";
        for (int i = 0; i < ladders; ++i)
        {
            auto& [row, col] = ladderCells[i];
            if (!ReadPoolCell(input, row, col) || board.GetPumpkinAt(col, row) == nullptr ||
                board.GetLadderAt(col, row))
                return "V11 preset ladder requires a pumpkin";
            for (int j = 0; j < i; ++j)
                if (ladderCells[j] == ladderCells[i]) return "Duplicate V11 preset ladder";
        }
        PvzRl::V8::Scope source({"preset"});
        for (int i = 0; i < ladders; ++i)
            board.AddALadder(ladderCells[i].second, ladderCells[i].first);
    }'''),
    ], None)
    patch("Lawn/Board.cpp", [
        add("\taLadder->mGridY = theGridY;",
            '\tPvzRl::V8::Emit("ladder_added", mGridItems.DataArrayGetID(aLadder), 0, theGridY, theGridX);'),
        add("\tmCurrentWave++;",
            '\tPvzRl::V8::Emit("wave_spawn", 0, 0, -1, -1, mCurrentWave, mChallenge->mSurvivalStage + 1);'),
    ], None)
    patch("Lawn/Zombie.cpp", [
        add("void Zombie::UpdateLadder()\n{",
            '\tPvzRl::V8::Scope v11Source(PvzRl::V8::ZombieSource(*this, "ladder_zombie"));'),
        ("\t\tif (FindPlantTarget(ZombieAttackType::ATTACKTYPE_LADDER))",
         "\t\tif (auto* target = FindPlantTarget(ZombieAttackType::ATTACKTYPE_LADDER))"),
        add("\t\t\tmZombiePhase = ZombiePhase::PHASE_LADDER_PLACING;",
            '\t\t\tPvzRl::V8::Emit("ladder_started", mBoard->mZombies.DataArrayGetID(this), int(mZombieType), mRow, target->mPlantCol);'),
    ], None)
    patch("Lawn/GridItem.cpp", [
        add("void GridItem::GridItemDie()\n{", '''    if (!mDead && mBoard && mGridItemType == GRIDITEM_LADDER && PvzRl::V8::enabled)
        PvzRl::V8::Emit("ladder_lost", mBoard->mGridItems.DataArrayGetID(this), 0, mGridY, mGridX);'''),
    ], "../PvzRlV8Events.h")
    patch("Lawn/Plant.cpp", [
        ("\t\t\taClosestLadder->GridItemDie();",
         '\t\t\tPvzRl::V8::Scope v11Source(PvzRl::V8::PlantSource(*this, "magnet"));\n\t\t\taClosestLadder->GridItemDie();'),
    ], None)
    patch("Lawn/Projectile.cpp", [
        ('SEED_COBCANNON, mRow, -1);', 'SEED_COBCANNON, mRow, -1, static_cast<int>(mCobTargetX));'),
    ], None)
