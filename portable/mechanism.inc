// SPDX-License-Identifier: LGPL-3.0-or-later
#include <unordered_set>

namespace
{
struct LabTrace
{
    std::unordered_set<unsigned int> converted;
    std::array<float, MAX_GRID_SIZE_Y> leftmost{};
    std::uint64_t chilled = 0, frozen = 0, buttered = 0, eating = 0;
    bool collect = true;
};
LabTrace lab;

const char* LabReset(LawnApp& app, std::istringstream& input)
{
    unsigned int seed;
    int terrain, sun, mowers, collect, imitates;
    std::array<int, 10> deck;
    if (!(input >> seed >> terrain >> sun >> mowers >> collect >> imitates) || terrain < 0 || terrain > 4 ||
        imitates < -1 || imitates >= SEED_GATLINGPEA ||
        sun < 0 || sun > 9990 || (mowers != 0 && mowers != 1) || (collect != 0 && collect != 1))
        return "Invalid lab initialization";
    for (int& card : deck)
        if (!(input >> card) || card < -1 || card > SEED_IMITATER || (card == SEED_IMITATER && imitates < 0))
            return "Invalid lab card";
    if (!app.mPlayerInfo)
    {
        std::istringstream empty;
        if (const auto* error = PvzRlPoolInput(app, "start_pool_endless", empty))
            return error;
    }
    PvzRl::research = true;
    app.KillDialog(DIALOG_GAME_OVER);
    app.mRandSeed = seed;
    app.mAppRandSeed = seed;
    Sexy::SRand(seed);
    std::srand(seed);
    app.PreNewGame(static_cast<GameMode>(GAMEMODE_SURVIVAL_ENDLESS_STAGE_1 + terrain), false);
    auto& board = *app.mBoard;
    board.mSunMoney = sun;
    board.mShowShovel = true;
    for (auto* item : board.mGridItems)
        if (item->mGridItemType == GRIDITEM_GRAVESTONE)
            item->mDead = true;
    board.ProcessDeleteQueue();
    if (mowers)
        board.InitLawnMowers();
    for (int i = 0; i < static_cast<int>(deck.size()); ++i)
    {
        auto& packet = board.mSeedBank->mSeedPackets[i];
        packet.SetPacketType(static_cast<SeedType>(deck[i]),
            deck[i] == SEED_IMITATER ? static_cast<SeedType>(imitates) : SEED_NONE);
    }
    board.mSeedBank->RefreshAllPackets();
    app.StartPlaying();
    PvzRl::battleFrames = 0;
    PvzRl::measured = {};
    lab = {};
    lab.leftmost.fill(1000.0f);
    lab.collect = collect != 0;
    return nullptr;
}

const char* LabInput(LawnApp& app, const std::string& operation, std::istringstream& input)
{
    if (!PvzRl::ResearchEnabled())
        return "Mechanism commands require an isolated hidden research session";
    if (operation == "lab_reset")
        return LabReset(app, input);
    if (!PvzRl::research || !app.mBoard || !PoolCanAct(*app.mBoard) || PvzRl::battleFrames != 0)
        return "Lab setup requires a fresh research board";
    auto& board = *app.mBoard;
    int row, col;
    if (operation == "lab_grave")
    {
        if (!ReadPoolCell(input, row, col) || !board.StageIsNight() || !board.CanAddGraveStoneAt(col, row))
            return "Gravestone requires an unoccupied night land cell";
        board.AddAGraveStone(col, row);
        return nullptr;
    }
    if (operation == "lab_plant")
    {
        int seed;
        if (!(input >> seed) || seed < 0 || seed >= SEED_IMITATER || !ReadPoolCell(input, row, col) ||
            board.CanPlantAt(col, row, static_cast<SeedType>(seed)) != PLANTING_OK)
            return "Illegal lab setup plant";
        auto& packet = board.mSeedBank->mSeedPackets[9];
        const auto old = packet.mPacketType;
        const auto target = packet.mImitaterType;
        const auto sun = board.mSunMoney;
        packet.SetPacketType(static_cast<SeedType>(seed), SEED_NONE);
        packet.mRefreshing = false;
        packet.Activate();
        board.mSunMoney = 9990;
        std::istringstream plant("9 " + std::to_string(row) + " " + std::to_string(col));
        const auto* error = PvzRlPoolInput(app, "plant", plant);
        packet.SetPacketType(old, target);
        if (old != SEED_NONE)
        {
            packet.mRefreshing = false;
            packet.Activate();
        }
        board.mSunMoney = sun;
        return error;
    }
    if (operation == "lab_zombie")
    {
        int type, x, hpPercent, chill;
        if (!(input >> type >> row >> x >> hpPercent >> chill) || type < 0 || type >= NUM_ZOMBIE_TYPES ||
            type == ZOMBIE_BOSS || type == ZOMBIE_BOBSLED || row < 0 || row >= MAX_GRID_SIZE_Y ||
            board.mPlantRow[row] == PLANTROW_DIRT || x < 0 || x > 950 ||
            hpPercent < 10 || hpPercent > 100 || (chill != 0 && chill != 1))
            return "Invalid lab zombie";
        const bool aquatic = type == ZOMBIE_DUCKY_TUBE || type == ZOMBIE_SNORKEL || type == ZOMBIE_DOLPHIN_RIDER;
        if (type != ZOMBIE_BALLOON && aquatic != (board.mPlantRow[row] == PLANTROW_POOL))
            return "Zombie type and row disagree";
        auto* zombie = board.AddZombieInRow(static_cast<ZombieType>(type), row, Zombie::ZOMBIE_WAVE_DEBUG);
        if (!zombie)
            return "Zombie array is full";
        if (type != ZOMBIE_BUNGEE)
        {
            zombie->mPosX = x;
            zombie->mX = x;
        }
        zombie->mBodyHealth = std::max(1, zombie->mBodyHealth * hpPercent / 100);
        zombie->mHelmHealth = zombie->mHelmHealth * hpPercent / 100;
        zombie->mShieldHealth = zombie->mShieldHealth * hpPercent / 100;
        zombie->mFlyingHealth = zombie->mFlyingHealth * hpPercent / 100;
        if (chill)
            zombie->ApplyChill(false);
        return nullptr;
    }
    return "Unknown lab command";
}

void LabTick(Board& board)
{
    for (auto* zombie : board.mZombies)
    {
        const auto id = board.mZombies.DataArrayGetID(zombie);
        if (zombie->mMindControlled)
            lab.converted.insert(id);
        else if (zombie->mDead || zombie->IsDeadOrDying())
            PvzRl::measured.eliminated.insert(id);
        else
        {
            auto& left = lab.leftmost[zombie->mRow];
            left = std::min(left, zombie->mPosX);
            lab.chilled += zombie->mChilledCounter > 0;
            lab.frozen += zombie->mIceTrapCounter > 0;
            lab.buttered += zombie->mButteredCounter > 0;
            lab.eating += zombie->mIsEating;
        }
    }
    if (lab.collect && PvzRl::battleFrames % 20 == 0 && PoolCanAct(board))
        for (auto* coin : board.mCoins)
            if (!coin->mDead && !coin->mIsBeingCollected && coin->IsSun())
                coin->MouseDown(0, 0, 1);
}

void LabState(std::ostream& out, Board& board)
{
    const auto& measured = PvzRl::measured;
    out << ",\"measurement\":{\"damage\":" << measured.damage
        << ",\"income\":" << measured.income << ",\"spent\":" << measured.spent
        << ",\"produced\":" << measured.produced << ",\"eliminated\":" << measured.eliminated.size()
        << ",\"bite_damage\":" << measured.biteDamage << ",\"fog_offset\":" << board.mFogOffset
        << ",\"converted\":" << lab.converted.size() << ",\"chilled\":" << lab.chilled
        << ",\"frozen\":" << lab.frozen << ",\"buttered\":" << lab.buttered
        << ",\"eating\":" << lab.eating << ",\"leftmost\":[";
    for (int i = 0; i < MAX_GRID_SIZE_Y; ++i)
        out << (i ? "," : "") << lab.leftmost[i];
    out << "]}";
}
}
