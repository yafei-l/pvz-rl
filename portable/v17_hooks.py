"""Hidden-only optical annotations for training and V17 validation."""
from pathlib import Path


def install(source, patch):
    for name in ("v17_render.h", "v17_capture.inc"):
        target = "PvzRlV17Render.h" if name.endswith(".h") else "PvzRlV17Capture.inc"
        (source / "src" / target).write_bytes(Path(__file__).with_name(name).read_bytes())
    patch("Lawn/Board.cpp", [
        ("""		for (Plant* aPlant : mPlants)
		{
			if (aPlant->mDead)
				continue;
			if (aPlant->mOnBungeeState == PlantOnBungeeState::NOT_ON_BUNGEE)""",
         """		for (Plant* aPlant : mPlants)
		{
			if (aPlant->mDead || (PvzRl::V17::hiddenPlant &&
			    PvzRl::V17::hiddenPlant == mPlants.DataArrayGetID(aPlant)))
				continue;
			if (aPlant->mOnBungeeState == PlantOnBungeeState::NOT_ON_BUNGEE)"""),
        ("""		for (Zombie* aZombie : mZombies)
		{
			if (aZombie->mDead)
				continue;
			if (aZombie->mZombieType == ZombieType::ZOMBIE_BOSS)""",
         """		for (Zombie* aZombie : mZombies)
		{
			if (aZombie->mDead || (PvzRl::V17::hiddenZombie &&
			    PvzRl::V17::hiddenZombie == mZombies.DataArrayGetID(aZombie)))
				continue;
			if (aZombie->mZombieType == ZombieType::ZOMBIE_BOSS)"""),
    ], "../PvzRlV17Render.h")
    patch("PvzRlPool.inc", [
        ('            << ",\\"phase\\":" << zombie->mZombiePhase',
         '''            << ",\\"helm\\":" << zombie->mHelmType << ",\\"shield\\":" << zombie->mShieldType
            << ",\\"has_head\\":" << JsonBool(zombie->mHasHead) << ",\\"has_object\\":" << JsonBool(zombie->mHasObject)
            << ",\\"altitude\\":" << zombie->mAltitude << ",\\"target_col\\":" << zombie->mTargetCol
            << ",\\"phase\\":" << zombie->mZombiePhase'''),
    ], None)
    patch("PvzRlBridge.inc", [
        ('#include "PvzRlV8Preset.inc"', '#include "PvzRlV8Preset.inc"\n#include "PvzRlV17Capture.inc"'),
        ('    else if (operation == "v9_capture")',
         '''    else if (operation.starts_with("v17_"))
        return V17Command(app, operation, command);
    else if (operation == "v9_capture")'''),
    ], None)
