// SPDX-License-Identifier: LGPL-3.0-or-later

#include <array>
#include <utility>

#include "Lawn/Challenge.h"
#include "Lawn/CursorObject.h"
#include "Lawn/Cutscene.h"
#include "Lawn/LawnMower.h"
#include "Lawn/SeedPacket.h"
#include "Lawn/System/ProfileMgr.h"
#include "Lawn/Widget/SeedChooserScreen.h"

namespace
{
constexpr GameMode PoolEndless = GameMode::GAMEMODE_SURVIVAL_ENDLESS_STAGE_3;

bool PvzRlPoolMode(const LawnApp& app)
{
    return app.mGameMode == PoolEndless || PvzRl::research;
}

bool PvzRlPoolChoosing(const LawnApp& app)
{
    return PvzRlPoolMode(app) && app.mGameScene == GameScenes::SCENE_LEVEL_INTRO &&
        app.mBoard && app.mBoard->mCutScene->mSeedChoosing && app.mSeedChooserScreen;
}

const char* JsonBool(bool value)
{
    return value ? "true" : "false";
}

bool PoolCanAct(Board& board)
{
    return board.mApp->mGameScene == GameScenes::SCENE_PLAYING && !board.mPaused &&
        board.mApp->GetDialogCount() == 0;
}

bool PoolCursorFree(Board& board)
{
    return board.mCursorObject->mCursorType == CURSOR_TYPE_NORMAL;
}

bool PoolSeedAvailable(SeedChooserScreen& chooser, SeedType seed)
{
    return chooser.mApp->HasSeedType(seed) && !chooser.SeedNotAllowedToPick(seed) &&
        !chooser.SeedNotAllowedDuringTrial(seed);
}

auto PoolCell(Board& board, int row, int col)
{
    return std::pair{board.GridToPixelX(col, row) + 40, board.GridToPixelY(col, row) + 40};
}

bool ReadPoolCell(std::istringstream& command, int& row, int& col)
{
    return (command >> row >> col) && row >= 0 && row < MAX_GRID_SIZE_Y && col >= 0 && col < MAX_GRID_SIZE_X;
}

template<class Allowed>
void PoolCellMask(std::ostream& out, Allowed allowed)
{
    out << '[';
    for (int row = 0; row < MAX_GRID_SIZE_Y; ++row)
    {
        unsigned int mask = 0;
        for (int col = 0; col < MAX_GRID_SIZE_X; ++col)
            if (allowed(row, col))
                mask |= 1u << col;
        out << (row ? "," : "") << mask;
    }
    out << ']';
}

bool PoolCanDig(Board& board, int x, int y)
{
    return board.mShowShovel && PoolCursorFree(board) && board.CanInteractWithBoardButtons() &&
        board.ToolHitTest(x, y);
}

bool PoolCanFire(Board& board, int x, int y)
{
    if (board.mCursorObject->mCursorType != CURSOR_TYPE_COBCANNON_TARGET)
        return false;
    auto* plant = board.mPlants.DataArrayTryToGet(board.mCursorObject->mCobCannonPlantID);
    if (!plant || plant->NotOnGround() || plant->mState != STATE_COBCANNON_READY)
        return false;
    const int dx = x - board.mCobCannonMouseX;
    const int dy = y - board.mCobCannonMouseY;
    return y >= 80 && (board.mCobCannonCursorDelayCounter <= 0 || dx * dx + dy * dy >= 100 * 100);
}

SeedType PoolPacketSeed(const SeedPacket& packet)
{
    return packet.mPacketType == SEED_IMITATER ? packet.mImitaterType : packet.mPacketType;
}

void PvzRlPoolBoard(std::ostream& out, Board& board)
{
    const bool acting = PoolCanAct(board);
    const bool cursorFree = PoolCursorFree(board);
    out << ",\"sun_pending\":" << board.CountSunBeingCollected()
        << ",\"waves_per_stage\":" << board.mNumWaves
        << ",\"waves_per_flag\":" << board.GetNumWavesPerFlag()
        << ",\"flags\":" << board.GetSurvivalFlagsCompleted()
        << ",\"stage\":" << board.mChallenge->mSurvivalStage + 1
        << ",\"stage_end_countdown\":" << board.mNextSurvivalStageCounter
        << ",\"terrain\":[";
    for (int row = 0; row < MAX_GRID_SIZE_Y; ++row)
        out << (row ? "," : "") << (board.mPlantRow[row] == PLANTROW_POOL ? "\"pool\"" :
            board.mPlantRow[row] == PLANTROW_DIRT ? "\"inactive\"" : board.StageHasRoof() ? "\"roof\"" : "\"land\"");
    out << "],\"plant_details\":[";
    const char* sep = "";
    for (auto* plant : board.mPlants)
    {
        if (plant->mDead)
            continue;
        out << sep << "{\"id\":" << board.mPlants.DataArrayGetID(plant)
            << ",\"type\":" << plant->mSeedType << ",\"imitates\":" << plant->mImitaterType
            << ",\"row\":" << plant->mRow << ",\"col\":" << plant->mPlantCol
            << ",\"hp\":" << plant->mPlantHealth << ",\"max_hp\":" << plant->mPlantMaxHealth
            << ",\"state\":" << plant->mState << ",\"state_ticks\":" << plant->mStateCountdown
            << ",\"asleep\":" << JsonBool(plant->mIsAsleep)
            << ",\"grounded\":" << JsonBool(!plant->NotOnGround())
            << ",\"bungee_state\":" << plant->mOnBungeeState
            << ",\"can_aim_cob\":" << JsonBool(acting && cursorFree && !plant->NotOnGround() &&
                                              plant->mState == STATE_COBCANNON_READY) << '}';
        sep = ",";
    }
    out << "],\"zombie_details\":[";
    sep = "";
    for (auto* zombie : board.mZombies)
    {
        if (zombie->mDead || zombie->mFromWave == Zombie::ZOMBIE_WAVE_CUTSCENE)
            continue;
        const auto hitbox = zombie->GetZombieRect();
        out << sep << "{\"id\":" << board.mZombies.DataArrayGetID(zombie)
            << ",\"type\":" << zombie->mZombieType << ",\"row\":" << zombie->mRow
            << ",\"x\":" << zombie->mPosX << ",\"y\":" << zombie->mPosY
            << ",\"altitude\":" << zombie->mAltitude
            << ",\"velocity_x\":" << zombie->mVelX
            << ",\"rect\":[" << hitbox.mX << ',' << hitbox.mY << ',' << hitbox.mWidth << ',' << hitbox.mHeight << ']'
            << ",\"targetable\":[" << JsonBool(zombie->EffectedByDamage(1U))
            << ',' << JsonBool(zombie->EffectedByDamage(9U))
            << ',' << JsonBool(zombie->EffectedByDamage(11U))
            << ',' << JsonBool(zombie->EffectedByDamage(13U))
            << ',' << JsonBool(zombie->EffectedByDamage(127U)) << ']'
            << ",\"hp\":" << zombie->mBodyHealth << ",\"max_hp\":" << zombie->mBodyMaxHealth
            << ",\"helmet_hp\":" << zombie->mHelmHealth << ",\"shield_hp\":" << zombie->mShieldHealth
            << ",\"flying_hp\":" << zombie->mFlyingHealth
            << ",\"phase\":" << zombie->mZombiePhase << ",\"wave\":" << zombie->mFromWave
            << ",\"dying\":" << JsonBool(zombie->IsDeadOrDying())
            << ",\"eating\":" << JsonBool(zombie->mIsEating)
            << ",\"hypnotized\":" << JsonBool(zombie->mMindControlled)
            << ",\"in_pool\":" << JsonBool(zombie->mInPool)
            << ",\"chilled_ticks\":" << zombie->mChilledCounter
            << ",\"frozen_ticks\":" << zombie->mIceTrapCounter
            << ",\"buttered_ticks\":" << zombie->mButteredCounter << '}';
        sep = ",";
    }
    out << "],\"cob_projectiles\":[";
    sep = "";
    for (auto* projectile : board.mProjectiles)
    {
        if (projectile->mDead || projectile->mProjectileType != ProjectileType::PROJECTILE_COBBIG)
            continue;
        out << sep << "{\"id\":" << board.mProjectiles.DataArrayGetID(projectile)
            << ",\"age\":" << projectile->mProjectileAge
            << ",\"target_x\":" << projectile->mCobTargetX
            << ",\"target_row\":" << projectile->mCobTargetRow
            << ",\"z\":" << projectile->mPosZ << '}';
        sep = ",";
    }
    out << "],\"cards\":[";
    sep = "";
    for (int slot = 0; slot < board.mSeedBank->mNumPackets; ++slot)
    {
        auto& card = board.mSeedBank->mSeedPackets[slot];
        if (card.mPacketType == SEED_NONE)
            continue;
        const bool available = acting && cursorFree && card.CanPickUp();
        out << sep << "{\"slot\":" << slot << ",\"type\":" << card.mPacketType
            << ",\"imitates\":" << card.mImitaterType
            << ",\"cost\":" << board.GetCurrentPlantCost(card.mPacketType, card.mImitaterType)
            << ",\"cooldown\":" << (card.mRefreshing ? std::max(0, card.mRefreshTime - card.mRefreshCounter + 1) : 0)
            << ",\"active\":" << JsonBool(card.mActive)
            << ",\"available\":" << JsonBool(available) << ",\"plant_rows\":";
        if (available)
            PoolCellMask(out, [&](int row, int col) { return board.CanPlantAt(col, row, PoolPacketSeed(card)) == PLANTING_OK; });
        else
            out << "[0,0,0,0,0,0]";
        out << '}';
        sep = ",";
    }
    out << "],\"sun_pickups\":[";
    sep = "";
    for (auto* coin : board.mCoins)
    {
        if (coin->mDead || coin->mIsBeingCollected || !coin->IsSun())
            continue;
        out << sep << "{\"id\":" << board.mCoins.DataArrayGetID(coin)
            << ",\"x\":" << coin->mPosX + coin->mWidth / 2
            << ",\"y\":" << coin->mPosY + coin->mHeight / 2
            << ",\"value\":" << coin->GetSunValue() << ",\"motion\":" << coin->mCoinMotion
            << ",\"collectible\":" << JsonBool(acting) << '}';
        sep = ",";
    }
    out << "],\"mowers\":[";
    for (int row = 0; row < MAX_GRID_SIZE_Y; ++row)
    {
        out << (row ? "," : "") << "{\"row\":" << row;
        bool present = false;
        for (auto* mower : board.mLawnMowers)
        {
            if (mower->mDead || mower->mRow != row)
                continue;
            out << ",\"type\":" << mower->mMowerType << ",\"state\":" << mower->mMowerState
                << ",\"x\":" << mower->mPosX << ",\"visible\":" << JsonBool(mower->mVisible);
            present = true;
            break;
        }
        out << ",\"present\":" << JsonBool(present) << '}';
    }
    out << "],\"obstacles\":[";
    sep = "";
    for (const auto* item : board.mGridItems)
    {
        if (item->mDead || (item->mGridItemType != GRIDITEM_GRAVESTONE && item->mGridItemType != GRIDITEM_CRATER &&
            item->mGridItemType != GRIDITEM_LADDER))
            continue;
        out << sep << '[' << item->mGridY << ',' << item->mGridX << ',' << item->mGridItemType << ']';
        sep = ",";
    }
    out << "],\"night\":" << JsonBool(board.StageIsNight());
}

void PvzRlPoolState(std::ostream& out, LawnApp& app)
{
    auto& board = *app.mBoard;
    const bool lost = app.mGameScene == GameScenes::SCENE_ZOMBIES_WON;
    const bool choosing = PvzRlPoolChoosing(app);
    const bool acting = PoolCanAct(board);
    const char* phase = lost ? "lost" : choosing ? "choose_cards" :
        app.mGameScene == GameScenes::SCENE_PLAYING ? "battle" : "intro";
    out << ",\"scenario\":\"" << (PvzRl::research ? "mechanism" : "pool_endless") << "\",\"phase\":\"" << phase
        << "\",\"end_reason\":" << (lost ? "\"zombies_reached_house\"" : "null")
        << ",\"cob_aim\":";
    if (board.mCursorObject->mCursorType == CURSOR_TYPE_COBCANNON_TARGET)
        out << "{\"id\":" << board.mCursorObject->mCobCannonPlantID
            << ",\"guard_ticks\":" << board.mCobCannonCursorDelayCounter << '}';
    else
        out << "null";
    out << ",\"legal\":{\"advance\":" << JsonBool(acting)
        << ",\"advance_ui\":" << JsonBool(app.mGameScene == GameScenes::SCENE_LEVEL_INTRO && !choosing && !board.mPaused)
        << ",\"choose_cards\":" << JsonBool(choosing && app.GetDialogCount() == 0 &&
                                             app.mSeedChooserScreen->mChooseState == CHOOSE_NORMAL)
        << ",\"cancel_cursor\":" << JsonBool(acting && !PoolCursorFree(board))
        << ",\"shovel_rows\":";
    PoolCellMask(out, [&](int row, int col) {
        if (!acting)
            return false;
        const auto [x, y] = PoolCell(board, row, col);
        return PoolCanDig(board, x, y);
    });
    out << ",\"cob_target_rows\":";
    PoolCellMask(out, [&](int row, int col) {
        if (!acting)
            return false;
        const auto [x, y] = PoolCell(board, row, col);
        return PoolCanFire(board, x, y);
    });
    out << "},\"chooser\":";
    if (!choosing)
    {
        out << "null";
        return;
    }
    auto& chooser = *app.mSeedChooserScreen;
    out << "{\"slots\":" << board.mSeedBank->mNumPackets << ",\"available\":[";
    const char* sep = "";
    for (int index = 0; index < NUM_SEEDS_IN_CHOOSER; ++index)
    {
        const auto seed = static_cast<SeedType>(index);
        if (PoolSeedAvailable(chooser, seed))
        {
            out << sep << index;
            sep = ",";
        }
    }
    out << "],\"selected\":[";
    for (int slot = 0; slot < chooser.mSeedsInBank; ++slot)
    {
        const auto seed = chooser.FindSeedInBank(slot);
        out << (slot ? "," : "") << '[' << seed << ',' << chooser.mChosenSeeds[seed].mImitaterType << ']';
    }
    out << "],\"preview\":[";
    std::array<int, NUM_ZOMBIE_TYPES> preview{};
    for (auto* zombie : board.mZombies)
        if (!zombie->mDead && zombie->mFromWave == Zombie::ZOMBIE_WAVE_CUTSCENE &&
            zombie->mZombieType >= 0 && zombie->mZombieType < NUM_ZOMBIE_TYPES)
            ++preview[zombie->mZombieType];
    sep = "";
    for (int type = 0; type < static_cast<int>(preview.size()); ++type)
    {
        if (!preview[type])
            continue;
        out << sep << '[' << type << ',' << preview[type] << ']';
        sep = ",";
    }
    out << "]}";
}

const char* PoolEditCards(LawnApp& app, const std::string& operation, std::istringstream& command)
{
    if (!PvzRlPoolChoosing(app) || app.GetDialogCount() || app.mSeedChooserScreen->mChooseState != CHOOSE_NORMAL)
        return "The seed chooser is not accepting input";
    auto& chooser = *app.mSeedChooserScreen;
    const int slots = app.mBoard->mSeedBank->mNumPackets;
    if (operation == "commit_cards")
    {
        if (chooser.mSeedsInBank != slots)
            return "Fill the seed bank before starting";
        PvzRl::confirmSeedWarnings = true;
        chooser.OnStartButton();
        PvzRl::confirmSeedWarnings = false;
        return nullptr;
    }
    int seed;
    if (!(command >> seed) || seed < 0 || seed >= NUM_SEEDS_IN_CHOOSER)
        return "Invalid card";
    auto& chosen = chooser.mChosenSeeds[seed];
    if (operation == "unpick_card")
    {
        if (chosen.mSeedState != SEED_IN_BANK)
            return "Card is not selected";
        chooser.ClickedSeedInBank(chosen);
    }
    else
    {
        if (chooser.mSeedsInBank >= slots || !PoolSeedAvailable(chooser, static_cast<SeedType>(seed)) ||
            chosen.mSeedState == SEED_IN_BANK)
            return "Card is unavailable";
        if (seed == SEED_IMITATER)
        {
            int target;
            if (!(command >> target) || target < 0 || target >= SEED_GATLINGPEA ||
                !PoolSeedAvailable(chooser, static_cast<SeedType>(target)))
                return "Imitater needs an unlocked basic plant";
            chosen.mSeedState = SEED_IN_CHOOSER;
            chosen.mImitaterType = static_cast<SeedType>(target);
            chosen.mX = chooser.mImitaterButton->mX;
            chosen.mY = chooser.mImitaterButton->mY;
        }
        chooser.ClickedSeedInChooser(chosen);
    }
    for (auto& moving : chooser.mChosenSeeds)
        chooser.LandFlyingSeed(moving);
    chooser.UpdateImitaterButton();
    return nullptr;
}

const char* PoolChooseCards(LawnApp& app, std::istringstream& command)
{
    if (!PvzRlPoolChoosing(app) || app.GetDialogCount() || app.mSeedChooserScreen->mChooseState != CHOOSE_NORMAL)
        return "The seed chooser is not accepting cards";
    auto& chooser = *app.mSeedChooserScreen;
    const int slots = app.mBoard->mSeedBank->mNumPackets;
    int imitates;
    if (!(command >> imitates) || imitates < SEED_NONE || imitates >= SEED_GATLINGPEA ||
        (imitates != SEED_NONE && !PoolSeedAvailable(chooser, static_cast<SeedType>(imitates))))
        return "Imitater needs an unlocked basic plant";

    std::array<bool, NUM_SEEDS_IN_CHOOSER> seen{};
    std::array<int, SEEDBANK_MAX> deck{};
    for (int slot = 0; slot < slots; ++slot)
    {
        int seed;
        if (!(command >> seed) || seed < 0 || seed >= NUM_SEEDS_IN_CHOOSER || seen[seed] ||
            !PoolSeedAvailable(chooser, static_cast<SeedType>(seed)))
            return "Fill all slots with distinct unlocked cards";
        seen[seed] = true;
        deck[slot] = seed;
    }
    std::string extra;
    if ((command >> extra) || seen[SEED_IMITATER] != (imitates != SEED_NONE))
        return "Wrong card count or missing Imitater target";

    for (auto& seed : chooser.mChosenSeeds)
        chooser.LandFlyingSeed(seed);
    while (chooser.mSeedsInBank > 0)
    {
        const auto seed = chooser.FindSeedInBank(chooser.mSeedsInBank - 1);
        chooser.ClickedSeedInBank(chooser.mChosenSeeds[seed]);
        chooser.LandFlyingSeed(chooser.mChosenSeeds[seed]);
    }
    for (int slot = 0; slot < slots; ++slot)
    {
        auto& seed = chooser.mChosenSeeds[deck[slot]];
        if (seed.mSeedType == SEED_IMITATER)
        {
            seed.mSeedState = SEED_IN_CHOOSER;
            seed.mImitaterType = static_cast<SeedType>(imitates);
            seed.mX = chooser.mImitaterButton->mX;
            seed.mY = chooser.mImitaterButton->mY;
        }
        chooser.ClickedSeedInChooser(seed);
        chooser.LandFlyingSeed(seed);
    }
    chooser.UpdateImitaterButton();
    // Submitting the whole loadout explicitly confirms optional chooser warnings.
    PvzRl::confirmSeedWarnings = true;
    chooser.OnStartButton();
    PvzRl::confirmSeedWarnings = false;
    return nullptr;
}

const char* PvzRlPoolInput(LawnApp& app, const std::string& operation, std::istringstream& command)
{
    if (operation == "start_pool_endless")
    {
        if (!app.mTitleScreen || app.mGameScene != GameScenes::SCENE_LOADING || app.mPlayerInfo ||
            app.mProfileMgr->GetAnyProfile())
            return "Pool Endless requires a fresh experimental profile";
        app.mPlayerInfo = app.mProfileMgr->AddProfile("PoolEndlessRL");
        if (!app.mPlayerInfo)
            return "Could not create the experimental profile";
        auto& profile = *app.mPlayerInfo;
        profile.mFinishedAdventure = 1;
        for (int item = STORE_ITEM_PLANT_GATLINGPEA; item <= STORE_ITEM_PLANT_IMITATER; ++item)
            profile.mPurchases[item] = 1;
        profile.mPurchases[STORE_ITEM_PACKET_UPGRADE] = 4;
        profile.mPurchases[STORE_ITEM_POOL_CLEANER] = 1;
        app.mProfileMgr->Save();
        app.WriteCurrentUserConfig();
        app.FastLoad(PoolEndless);
        return nullptr;
    }
    if (!PvzRlPoolMode(app) || !app.mBoard)
        return "Unknown input";
    if (operation == "choose_cards")
        return PoolChooseCards(app, command);
    if (operation == "pick_card" || operation == "unpick_card" || operation == "commit_cards")
        return PoolEditCards(app, operation, command);

    auto& board = *app.mBoard;
    if (!PoolCanAct(board))
        return "This action requires an active battle";
    if (operation == "cancel_cursor")
        board.RefreshSeedPacketFromCursor();
    else if (operation == "plant")
    {
        int slot, row, col;
        if (!(command >> slot) || slot < 0 || slot >= board.mSeedBank->mNumPackets || !ReadPoolCell(command, row, col))
            return "Plant expects a card slot, row and column";
        auto& card = board.mSeedBank->mSeedPackets[slot];
        if (!PoolCursorFree(board) || !card.CanPickUp() || board.CanPlantAt(col, row, PoolPacketSeed(card)) != PLANTING_OK)
            return "The card cannot be planted in this cell";
        const auto [x, y] = PoolCell(board, row, col);
        card.MouseDown(x, y, 1);
        board.MouseDownWithPlant(x, y, 1);
    }
    else if (operation == "shovel")
    {
        int row, col;
        if (!ReadPoolCell(command, row, col))
            return "Shovel expects a row and column";
        const auto [x, y] = PoolCell(board, row, col);
        if (!PoolCanDig(board, x, y))
            return "There is no shovel target at this cell";
        board.PickUpTool(GameObjectType::OBJECT_TYPE_SHOVEL);
        board.MouseDownWithTool(x, y, 1, CURSOR_TYPE_SHOVEL);
    }
    else if (operation == "collect_sun")
    {
        std::string target;
        command >> target;
        if (target == "all")
        {
            for (auto* coin : board.mCoins)
                if (coin->IsSun() && !coin->mDead && !coin->mIsBeingCollected)
                    coin->MouseDown(0, 0, 1);
        }
        else
        {
            std::istringstream idText(target);
            unsigned int id;
            if (!(idText >> id) || (idText >> target))
                return "Collect expects a sun ID or all";
            auto* coin = board.mCoins.DataArrayTryToGet(id);
            if (!coin || coin->mDead || coin->mIsBeingCollected || !coin->IsSun())
                return "Sun is no longer collectible";
            coin->MouseDown(0, 0, 1);
        }
    }
    else if (operation == "aim_cob")
    {
        unsigned int id;
        if (!(command >> id))
            return "Aim expects a Cob Cannon ID";
        auto* plant = board.mPlants.DataArrayTryToGet(id);
        if (!PoolCursorFree(board) || !plant || plant->NotOnGround() || plant->mState != STATE_COBCANNON_READY)
            return "Cob Cannon is not ready to aim";
        const auto [x, y] = PoolCell(board, plant->mRow, plant->mPlantCol);
        plant->MouseDown(x, y, 1);
    }
    else if (operation == "fire_cob")
    {
        int row, col;
        if (!ReadPoolCell(command, row, col))
            return "Fire expects a target row and column";
        const auto [x, y] = PoolCell(board, row, col);
        if (!PoolCanFire(board, x, y))
            return "No aimed cannon or target is within the misclick guard";
        board.MouseDownCobcannonFire(x, y, 1);
    }
    else
        return "Unknown input";
    return nullptr;
}
} // namespace
