"""Pinned V8-only observation hooks and isolated profile initialization."""

from pathlib import Path


def install(source, patch):
    (source / "src/PvzRlV8Events.h").write_bytes(Path(__file__).with_name("v8_events.h").read_bytes())
    (source / "src/PvzRlV8Preset.inc").write_bytes(Path(__file__).with_name("v8_preset.inc").read_bytes())
    root = "PvzRlV8Events.h"

    def edit(relative, changes, include=None):
        patch(relative, changes, include)

    def lawn(name, changes):
        edit(f"Lawn/{name}.cpp", changes, f"../{root}")

    def add(anchor, code):
        return anchor, f"{anchor}\n{code}"

    def scope(signature, expression):
        return add(signature + "\n{", f"\tPvzRl::V8::Scope v8Source({expression});")

    def source_for(family, kind):
        return f'PvzRl::V8::{family}Source(*this, "{kind}")'

    def hurt(anchor, target):
        return anchor, f"const int v8Before = {target}->mPlantHealth;\n\t{anchor}\n\tPvzRl::V8::PlantDamage(*{target}, v8Before);"

    edit("PvzRlPool.inc", [
        add("profile.mPurchases[STORE_ITEM_POOL_CLEANER] = 1;",
            "        if (PvzRl::V8::FirstAid()) profile.mPurchases[STORE_ITEM_FIRSTAID] = 1;"),
        add(r'out << ",\"sun_pending\":" << board.CountSunBeingCollected()',
            r'        << ",\"v8_first_aid\":" << JsonBool(board.mApp->mPlayerInfo->mPurchases[STORE_ITEM_FIRSTAID] > 0)'),
        (r'<< ",\"hp\":" << plant->mPlantHealth',
         r'<< ",\"production_countdown\":" << plant->mLaunchCounter' '\n'
         r'            << ",\"ladder\":" << JsonBool(board.GetLadderAt(plant->mPlantCol, plant->mRow) != nullptr)' '\n'
         r'            << ",\"hp\":" << plant->mPlantHealth'),
    ], root)
    edit("PvzRlBridge.inc", [
        add('#include "PvzRlMechanism.inc"', '#include "PvzRlV8Preset.inc"'),
        ("    if (error)\n        out", "    V8EventReply(out);\n    if (error)\n        out"),
        ('''    else if (const auto* error = operation.starts_with("lab_")''',
         '''    else if (operation == "v8_preset")
        return V8Preset(app, command);
    else if (const auto* error = operation.starts_with("lab_")'''),
    ])
    lawn("Board", [
        add("\t// upgrades and wall-nut first aid replace the original plant",
            "\tconst int v8Cost = PvzRl::V8::enabled ? GetCurrentPlantCost(aPlantingSeedType, SEED_NONE) : 0;"),
        ("\t\taNormalPlant->Die();\n\t}\n\tif ((aPlantingSeedType",
         '\t\tPvzRl::V8::Scope v8Source({"upgrade", 0, int(aPlantingSeedType)});\n\t\taNormalPlant->Die();\n\t}\n\tif ((aPlantingSeedType'),
        *[(f"if ({plant}->mSeedType == {kind})\n\t\t{{\n\t\t\t{plant}->Die();",
           f"if ({plant}->mSeedType == {kind})\n\t\t{{\n"
           f'\t\t\tPvzRl::V8::Scope v8Source({{"first_aid", 0, int(aPlantingSeedType)}});\n\t\t\t{plant}->Die();')
          for plant, kind in (("aNormalPlant", "aPlantingSeedType"), ("aPumpkinPlant", "SeedType::SEED_PUMPKINSHELL"))],
        ("\t\t\taRightPlant->Die();", '\t\t\tPvzRl::V8::Scope v8Source({"upgrade", 0, int(aPlantingSeedType)});\n\t\t\taRightPlant->Die();'),
        ("\t\tif (aPlantOnLawn.mUnderPlant)\n", '\t\tPvzRl::V8::Scope v8Source({"upgrade", 0, int(aPlantingSeedType)});\n\t\tif (aPlantOnLawn.mUnderPlant)\n'),
        ("\t\tmPlantsShoveled++;\n\t\taPlant->Die();", '\t\tmPlantsShoveled++;\n\t\tPvzRl::V8::Scope v8Source({"shovel"});\n\t\taPlant->Die();'),
        add("\t\tmSeedBank->mSeedPackets[mCursorObject->mSeedBankIndex].WasPlanted();",
            '\t\tPvzRl::V8::PlantEvent("plant_placed", *aPlant, 0, aPlant->mPlantHealth, v8Cost);'),
        add("void Board::AddSunMoney(int theAmount)\n{", "\tconst int v8Before = mSunMoney;"),
        add("\tmSunMoney = std::min(mSunMoney, 9990);",
            '\tPvzRl::V8::Emit("sun_credit", 0, -1, -1, -1, v8Before, mSunMoney, theAmount);'),
        add("\tif (PvzRl::research) PvzRl::measured.spent += theAmount;",
            '\tPvzRl::V8::Emit("sun_spent", 0, -1, -1, -1, mSunMoney + theAmount, mSunMoney, theAmount);'),
        add("\tif (PvzRl::research && aCoin->IsSun()) PvzRl::measured.produced += aCoin->GetSunValue();",
            '\tif (PvzRl::V8::enabled && aCoin->IsSun())\n'
            '\t\tPvzRl::V8::Emit("sun_produced", mCoins.DataArrayGetID(aCoin), int(theCoinMotion), -1, -1, 0, 0, aCoin->GetSunValue());'),
        scope("void Board::UpdateSunSpawning()", 'PvzRl::V8::Source{"sky"}'),
        add("if (aRowDist <= theRowRange && aRowDist >= -theRowRange && GetCircleRectOverlap(theX, theY, theRadius, aZombieRect))\n\t\t\t{",
            '\t\t\t\tif (PvzRl::V8::source.projectile && PvzRl::V8::source.type == SEED_COBCANNON)\n'
            '\t\t\t\t\tPvzRl::V8::ZombieEvent("cob_hit", *aZombie, PvzRl::V8::Health(*aZombie), PvzRl::V8::Health(*aZombie));'),
    ])
    lawn("Zombie", [
        scope("void Zombie::EatPlant(Plant* thePlant)", source_for("Zombie", "bite")),
        hurt("\tthePlant->mPlantHealth -= DAMAGE_PER_EAT;\n\tthePlant->mRecentlyEatenCountdown = 50;", "thePlant"),
        scope("void Zombie::UpdateZombieJackInTheBox()", source_for("Zombie", "jack")),
        add("Projectile* aProjectile = mBoard->AddProjectile(aOriginX, aOriginY, mRenderOrder, mRow, ProjectileType::PROJECTILE_BASKETBALL);",
            '\tif (PvzRl::V8::enabled)\n\t{\n'
            '\t\tconst auto id = mBoard->mProjectiles.DataArrayGetID(aProjectile);\n'
            '\t\tauto source = PvzRl::V8::ZombieSource(*this, "catapult");\n'
            '\t\tsource.projectile = id;\n\t\tPvzRl::V8::projectiles[id] = source;\n\t}'),
        scope("void Zombie::SquishAllInSquare(int theX, int theY, ZombieAttackType theAttackType)",
              'PvzRl::V8::ZombieSource(*this, mZombieType == ZOMBIE_ZAMBONI ? "zamboni" : '
              '(mZombieType == ZOMBIE_GARGANTUAR || mZombieType == ZOMBIE_REDEYE_GARGANTUAR) ? "gargantuar" : "crush")'),
        add("\taPlant->mOnBungeeState = PlantOnBungeeState::RISING_WITH_BUNGEE;",
            '\tPvzRl::V8::Scope v8Source(PvzRl::V8::ZombieSource(*this, "bungee"));\n'
            '\tPvzRl::V8::PlantEvent("plant_loss", *aPlant, aPlant->mPlantHealth, aPlant->mPlantHealth);'),
        add("void Zombie::TakeDamage(int theDamage, unsigned int theDamageFlags)\n{", "\tPvzRl::V8::Damage v8Damage{*this};"),
        add("void Zombie::ApplyBurn()\n{",
            '\tif (PvzRl::V8::enabled && !IsDeadOrDying() && mBodyHealth < 1800 && mZombieType != ZOMBIE_BOSS)\n'
            '\t\tPvzRl::V8::ZombieEvent("burn_kill", *this, PvzRl::V8::Health(*this), PvzRl::V8::Health(*this));'),
        add("void Zombie::DieNoLoot()\n{",
            '\tif (PvzRl::V8::enabled && !mDead) PvzRl::V8::ZombieEvent("zombie_removed", *this, PvzRl::V8::Health(*this), PvzRl::V8::Health(*this));'),
    ])
    lawn("Plant", [
        scope("void Plant::UpdateProductionPlant()", source_for("Plant", "production")),
        scope("void Plant::ImitaterMorph()", source_for("Plant", "morph")),
        scope("void Plant::DoSpecial()", source_for("Plant", "special")),
        add('\tPvzRl::V8::Scope v8Source(PvzRl::V8::PlantSource(*this, "special"));',
            '\tPvzRl::V8::PlantEvent("activation", *this, mPlantHealth, mPlantHealth);'),
        scope("void Plant::UpdateSquash()", source_for("Plant", "special")),
        add("\t\t\t\tDoSquashDamage();", '\t\t\t\tPvzRl::V8::PlantEvent("activation", *this, mPlantHealth, mPlantHealth);'),
        scope("void Plant::UpdateTanglekelp()", source_for("Plant", "special")),
        add("\t\t\tmState = PlantState::STATE_TANGLEKELP_GRABBING;",
            '\t\t\tPvzRl::V8::PlantEvent("activation", *this, mPlantHealth, mPlantHealth);'),
        scope("void Plant::UpdateCoffeeBean()", source_for("Plant", "natural")),
        ("\t\tif (mDisappearCountdown < 0)\n\t\t{\n\t\t\tDie();",
         '\t\tif (mDisappearCountdown < 0)\n\t\t{\n'
         '\t\t\tPvzRl::V8::Scope v8Source(PvzRl::V8::PlantSource(*this, "natural"));\n\t\t\tDie();'),
        add("\t\t\taPlant->mWakeUpCounter = 100;",
            '\t\t\tPvzRl::V8::PlantEvent("coffee_started", *aPlant, aPlant->mPlantHealth, aPlant->mPlantHealth);'),
        add("\tmState = PlantState::STATE_COBCANNON_FIRING;",
            '\tPvzRl::V8::PlantEvent("cob_fire", *this, theTargetX, theTargetY);'),
        add("Projectile* aProjectile = mBoard->AddProjectile(aOriginX, aOriginY, mRenderOrder - 1, theRow, aProjectileType);",
            '\tif (PvzRl::V8::enabled)\n\t{\n'
            '\t\tconst auto v8Id = mBoard->mProjectiles.DataArrayGetID(aProjectile);\n'
            '\t\tauto v8Source = PvzRl::V8::PlantSource(*this, "projectile");\n'
            '\t\tv8Source.projectile = v8Id;\n\t\tPvzRl::V8::projectiles[v8Id] = v8Source;\n\t}'),
        add("\tmSquished = true;", '\tPvzRl::V8::PlantEvent("plant_loss", *this, mPlantHealth, mPlantHealth);'),
        add("void Plant::Die()\n{",
            '\tauto v8Source = PvzRl::V8::source;\n'
            '\tif (PvzRl::V8::enabled && mBoard)\n\t{\n'
            '\t\tconst auto id = mBoard->mPlants.DataArrayGetID(this);\n'
            '\t\tif (auto stored = PvzRl::V8::fatalPlantHits.extract(id); stored && mPlantHealth < 0)\n'
            '\t\t\tv8Source = stored.mapped();\n\t}\n'
            '\tPvzRl::V8::Scope v8Scope(v8Source);\n'
            '\tif (!mDead && !mSquished && mOnBungeeState != PlantOnBungeeState::RISING_WITH_BUNGEE)\n'
            '\t\tPvzRl::V8::PlantEvent("plant_loss", *this, mPlantHealth, mPlantHealth);'),
    ])
    lookup = ('PvzRl::V8::enabled && mBoard ? [&] {\n'
              '\t\tconst auto id = mBoard->mProjectiles.DataArrayGetID(this);\n'
              '\t\tconst auto it = PvzRl::V8::projectiles.find(id);\n'
              '\t\treturn it != PvzRl::V8::projectiles.end() ? it->second : PvzRl::V8::Source{"projectile", id, -1, id};\n'
              '\t}() : PvzRl::V8::Source{}')
    lawn("Projectile", [
        scope("void Projectile::DoImpact(Zombie* theZombie)", lookup),
        scope("void Projectile::UpdateLobMotion()", lookup),
        hurt("aPlant->mPlantHealth -= aProjectileDef.mDamage;", "aPlant"),
        hurt("aPlant->mPlantHealth -= GetProjectileDef().mDamage;", "aPlant"),
        add("\t\tint aBeforeGargantuarCount = mBoard->GetLiveGargantuarCount();",
            '\t\tPvzRl::V8::Emit("cob_impact", PvzRl::V8::source.projectile, SEED_COBCANNON, mRow, -1);'),
        add("void Projectile::Die()\n{",
            "\tif (PvzRl::V8::enabled && mBoard) PvzRl::V8::projectiles.erase(mBoard->mProjectiles.DataArrayGetID(this));"),
    ])
    lawn("Coin", [
        add("void Coin::Die()\n{",
            '\tif (PvzRl::V8::enabled && !mDead && mBoard && IsSun() && !mIsBeingCollected)\n'
            '\t\tPvzRl::V8::Emit("sun_uncollected", mBoard->mCoins.DataArrayGetID(this), int(mType), -1, -1, 0, 0, GetSunValue());'),
        ("mBoard->AddSunMoney(aSunValue);",
         'PvzRl::V8::Scope v8Source({"sun", mBoard->mCoins.DataArrayGetID(this), int(mType)});\n'
         '\t\tmBoard->AddSunMoney(aSunValue);'),
    ])
    lawn("LawnMower", [
        add("if (mMowerState == LawnMowerState::MOWER_READY)\n\t{\n\t\tStartMower();",
            '\t\tPvzRl::V8::ZombieEvent("mower_trigger", *theZombie, 0, 0);'),
    ])
