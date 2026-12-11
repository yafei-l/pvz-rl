"""Stage the pinned upstream source for a stock or instrumented build."""

import argparse
import hashlib
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.3.0"
ARCHIVE_NAME = f"PvZ-Portable-{VERSION}.tar.gz"
SHA256 = "2b758cc17c13c21414bbf23c5ced8deabc1ca03c81a4cde87c4ac0a9d79c680c"
SOURCE = ROOT / "build" / "portable-source" / f"PvZ-Portable-{VERSION}"


def patch_source(relative, changes, include, *, source=SOURCE):
    path = source / "src" / relative
    contents = path.read_text(encoding="utf-8")
    for original, replacement in changes:
        if contents.count(original) != 1:
            raise ValueError(f"Hook did not match the pinned release: {relative}: {original[:80]!r}")
        contents = contents.replace(original, replacement)
    if include:
        contents = f'#include "{include}"\n' + contents
    path.write_text(contents, encoding="utf-8", newline="\n")


def prepare(stock, v8=False, v9=False, v11=False, v12=False, v13=False, v14=False, v15=False, v17=False,
            v17_1=False, v17_5=False):
    from functools import partial

    v17_1 = v17_1 or v17_5
    version = 'v17.5' if v17_5 else 'v17.1'
    source = SOURCE if not v17_1 else ROOT / 'build' / version / SOURCE.name
    patch = partial(patch_source, source=source)
    v17 = v17 or v17_1
    v14 = v14 or v15 or v17
    v13 = v13 or v14
    v12 = v12 or v13
    v11 = v11 or v12
    archive = ROOT / "third_party" / ARCHIVE_NAME
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Source SHA-256 mismatch: {archive}")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as snapshot:
            snapshot.extractall(source.parent, filter="data")
    if stock:
        return source

    for src, dst in (
        ("bridge.inc", "PvzRlBridge.inc"),
        ("pool.inc", "PvzRlPool.inc"),
        ("mechanism.inc", "PvzRlMechanism.inc"),
        ("settings.h", "PvzRlSettings.h"),
    ):
        (source / "src" / dst).write_bytes(Path(__file__).with_name(src).read_bytes())

    update_app = "bool LawnApp::UpdateApp()\n{"
    patch("LawnApp.cpp", [
        (update_app, '#include "PvzRlBridge.inc"\n\n' + update_app +
         """
	if (PvzRl::Controlled())
	{
		auto tick = [this] {
			if (mLoadingFailed || mCloseRequest)
			{
				Shutdown();
				return;
			}
			if (DoUpdateFrames())
			{
				ProcessSafeDeleteList();
				DoUpdateFramesF(1.0f);
				ProcessSafeDeleteList();
			}
			if (PvzRl::Draw() && !PvzRl::Studio())
				DrawDirtyStuff();
		};
		return PvzRlUpdate(*this, tick, [this] { ProcessSafeDeleteList(); },
			[this] { return ProcessDeferredMessages(false); });
	}"""),
        ("bool LawnApp::UpdateAppStep(bool* updated)\n{",
         "bool LawnApp::UpdateAppStep(bool* updated)\n{\n\tif (PvzRl::Controlled())\n"
         "\t\tthrow std::runtime_error(\"A synchronous modal dialog is unsupported in controlled mode\");"),
    ], "PvzRlSettings.h")
    patch("Lawn/Board.cpp", [
        ("\tmMainCounter++;", "\tmMainCounter++;\n\tif (PvzRl::Controlled() && mApp->mGameScene == GameScenes::SCENE_PLAYING)\n\t\t++PvzRl::battleFrames;"),
        ("void Board::UpdateZombieSpawning()\n{", "void Board::UpdateZombieSpawning()\n{\n\tif (PvzRl::research) return;"),
        ("void Board::UpdateSunSpawning()\n{", "void Board::UpdateSunSpawning()\n{\n\tif (PvzRl::research) return;"),
        ("mSunMoney += theAmount;", "mSunMoney += theAmount;\n\tif (PvzRl::research) PvzRl::measured.income += theAmount;"),
        ("mSunMoney -= theAmount;", "mSunMoney -= theAmount;\n\t\tif (PvzRl::research) PvzRl::measured.spent += theAmount;"),
        ("mZombies.DataArrayFree(aZombie);", "if (PvzRl::research && !aZombie->mMindControlled)\n"
         "\t\t\t\t\tPvzRl::measured.eliminated.insert(mZombies.DataArrayGetID(aZombie));\n"
         "\t\t\t\tmZombies.DataArrayFree(aZombie);"),
        ("aCoin->CoinInitialize(theX, theY, theCoinType, theCoinMotion);",
         "aCoin->CoinInitialize(theX, theY, theCoinType, theCoinMotion);\n"
         "\tif (PvzRl::research && aCoin->IsSun()) PvzRl::measured.produced += aCoin->GetSunValue();"),
    ], "../PvzRlSettings.h")
    patch("Lawn/Zombie.cpp", [
        (f"{health} -= {amount};",
         f"if (PvzRl::research && !mMindControlled && !IsDeadOrDying())\n"
         f"\t\tPvzRl::measured.damage += std::clamp({amount}, 0, std::max(0, {health}));\n"
         f"\t{health} -= {amount};")
        for health, amount in (("mBodyHealth", "theDamage"), ("mHelmHealth", "aDamageActual"),
                               ("mShieldHealth", "aDamageActual"), ("mFlyingHealth", "aDamageActual"))
    ] + [
        ("\tthePlant->mPlantHealth -= DAMAGE_PER_EAT;\n\tthePlant->mRecentlyEatenCountdown",
         "\tif (PvzRl::research) PvzRl::measured.biteDamage += std::clamp(thePlant->mPlantHealth, 0, int(DAMAGE_PER_EAT));\n"
         "\tthePlant->mPlantHealth -= DAMAGE_PER_EAT;\n\tthePlant->mRecentlyEatenCountdown"),
    ], "../PvzRlSettings.h")
    patch("Lawn/Widget/SeedChooserScreen.cpp", [
        ("\t// mSeedChooserAge is deliberately not initialized here",
         "\tmSeedChooserAge = 0;"),
        ("bool SeedChooserScreen::DisplayRepickWarningDialog(const char* theMessage)\n{",
         "bool SeedChooserScreen::DisplayRepickWarningDialog(const char* theMessage)\n{\n"
         "\tif (PvzRl::confirmSeedWarnings || PvzRl::Studio())\n\t\treturn true;"),
        ("if (!mBoard->mSeedBank->ContainsPoint(x, y) && !mAlmanacButton->IsMouseOver()",
         "if (!PvzRl::Studio() && !mBoard->mSeedBank->ContainsPoint(x, y) && !mAlmanacButton->IsMouseOver()"),
    ], "../../PvzRlSettings.h")
    patch("SexyAppFramework/platform/default/Window.cpp", [
        ("void SexyAppBase::MakeWindow()\n{",
         "void SexyAppBase::MakeWindow()\n{\n\tif (PvzRl::Studio())\n\t\tmIsWindowed = true;"),
        ("\t\tSDL_SetWindowFullscreen(mWindow.get(), !mIsWindowed);",
         "\t\tif (!PvzRl::Hidden())\n\t\t\tSDL_SetWindowFullscreen(mWindow.get(), !mIsWindowed);"),
        ("| SDL_WINDOW_HIGH_PIXEL_DENSITY | (!mIsWindowed ? SDL_WINDOW_FULLSCREEN : 0);",
         "| SDL_WINDOW_HIGH_PIXEL_DENSITY | (PvzRl::Hidden() ? SDL_WINDOW_HIDDEN : (!mIsWindowed && !PvzRl::Studio() ? SDL_WINDOW_FULLSCREEN : 0));"),
        ("SDL_GL_SetSwapInterval(1);", "SDL_GL_SetSwapInterval(PvzRl::Controlled() ? 0 : 1);"),
        ("mActive = !!(SDL_GetWindowFlags(mWindow.get()) & SDL_WINDOW_INPUT_FOCUS);",
         "mActive = PvzRl::Hidden() || !!(SDL_GetWindowFlags(mWindow.get()) & SDL_WINDOW_INPUT_FOCUS);"),
    ], "../../../PvzRlSettings.h")
    patch("SexyAppFramework/SexyAppBase.cpp", [
        ("bool SexyAppBase::DrawDirtyStuff()\n{", "bool SexyAppBase::DrawDirtyStuff()\n{\n\tif (!PvzRl::Draw())\n\t\treturn false;"),
        ("void SexyAppBase::Redraw(Rect* theClipRect)\n{", "void SexyAppBase::Redraw(Rect* theClipRect)\n{\n\tif (PvzRl::Hidden())\n\t\treturn;"),
        ("if (std::this_thread::get_id() == mPrimaryThreadId)\n\t\t\tSDL_ShowSimpleMessageBox",
         "if (!PvzRl::Hidden() && std::this_thread::get_id() == mPrimaryThreadId)\n\t\t\tSDL_ShowSimpleMessageBox"),
        ("void SexyAppBase::EnforceCursor()\n{", "void SexyAppBase::EnforceCursor()\n{\n\tif (PvzRl::Hidden())\n\t\treturn;"),
        ("\tmMusicInterface.reset(CreateMusicInterface());", "\tif (PvzRl::Hidden())\n\t\tmNoSoundNeeded = true;\n\tmMusicInterface.reset(CreateMusicInterface());"),
        ("bool SexyAppBase::OpenURL(const std::string& theURL, bool shutdownOnOpen)\n{", "bool SexyAppBase::OpenURL(const std::string& theURL, bool shutdownOnOpen)\n{\n\tif (PvzRl::Hidden())\n\t\treturn false;"),
    ], "../PvzRlSettings.h")
    patch("SexyAppFramework/platform/default/Input.cpp", [
        ("\tSDL_StartTextInput(mWindow.get());", "\tif (PvzRl::Hidden())\n\t\treturn false;\n\tSDL_StartTextInput(mWindow.get());"),
        ("\tSDL_StopTextInput(mWindow.get());", "\tif (!PvzRl::Hidden())\n\t\tSDL_StopTextInput(mWindow.get());"),
        ("if ((mRecordingDemoBuffer) && (!mShutdown))\n\t\t\tRecordDemoEvent(this, event);",
         """if (PvzRl::Studio())
		{
			const bool pointer = event.type == SDL_EVENT_MOUSE_MOTION ||
				event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP;
			const bool releasing = event.type == SDL_EVENT_MOUSE_BUTTON_UP && mWidgetManager->mDownButtons;
			if ((pointer && !PvzRl::studioManual && !releasing) || event.type == SDL_EVENT_MOUSE_WHEEL ||
				event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_KEY_UP || event.type == SDL_EVENT_TEXT_INPUT)
				return SDL_HasEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
		}
		if ((mRecordingDemoBuffer) && (!mShutdown))
			RecordDemoEvent(this, event);"""),
        ("mWidgetManager->MouseMove(x, y);\n\t\t\t\tbreak;\n\t\t\t}\n\n\t\t\tcase SDL_EVENT_MOUSE_BUTTON_DOWN:",
         "if (PvzRl::Studio())\n\t\t\t\t\tPvzRl::RecordStudioPointer(\"move\", x, y);\n"
         "\t\t\t\tmWidgetManager->MouseMove(x, y);\n\t\t\t\tbreak;\n\t\t\t}\n\n\t\t\tcase SDL_EVENT_MOUSE_BUTTON_DOWN:"),
        ("mWidgetManager->MouseDown(x, y, btn);",
         "if (PvzRl::Studio())\n\t\t\t\t\tPvzRl::RecordStudioPointer(\"down\", x, y, btn);\n"
         "\t\t\t\tmWidgetManager->MouseDown(x, y, btn);"),
        ("mWidgetManager->MouseUp(x, y, btn);",
         "if (PvzRl::Studio())\n\t\t\t\t\tPvzRl::RecordStudioPointer(\"up\", x, y, btn);\n"
         "\t\t\t\tmWidgetManager->MouseUp(x, y, btn);"),
    ], "../../../PvzRlSettings.h")
    patch("SexyAppFramework/sound/SDLSoundManager.cpp", [
        ("\tif (!MIX_Init())", "\tif (PvzRl::Hidden())\n\t\treturn;\n\n\tif (!MIX_Init())"),
    ], "../../PvzRlSettings.h")
    if v8 or v9 or v11:
        if __package__:
            from .v8_hooks import install
        else:
            from v8_hooks import install
        install(source, patch)
    if v9 or v11:
        if __package__:
            from .v9_hooks import install
        else:
            from v9_hooks import install
        install(source, patch)
    if v11:
        if __package__:
            from .v11_hooks import install
        else:
            from v11_hooks import install
        install(source, patch)
    if v12:
        if __package__:
            from .v12_hooks import install
        else:
            from v12_hooks import install
        install(source, patch)
    if v13:
        if __package__:
            from .v13_hooks import install
        else:
            from v13_hooks import install
        install(source, patch)
    if v14:
        if __package__:
            from .v14_hooks import install
        else:
            from v14_hooks import install
        install(patch)
    if v15:
        if __package__:
            from .v15_hooks import install
        else:
            from v15_hooks import install
        install(patch)
    if v17:
        if __package__:
            from .v17_hooks import install
        else:
            from v17_hooks import install
        install(source, patch)
    if v17_1:
        try:
            from .v17_1_hooks import install
        except ImportError:
            from v17_1_hooks import install
        install(source, patch)
    if v17_5:
        try:
            from .v17_5_hooks import install
        except ImportError:
            from v17_5_hooks import install
        install(patch)
    return source


def use_linux_fmt(source):
    """Use distro fmt when the Linux compiler lacks <format>."""
    for path in (source / "src").rglob("*"):
        if path.suffix not in (".cpp", ".h"):
            continue
        original = path.read_text(encoding="utf-8", errors="surrogateescape")
        updated = original.replace("#include <format>", "#include <fmt/format.h>")
        for symbol in ("format", "format_string", "vformat", "make_format_args"):
            updated = updated.replace(f"std::{symbol}", f"fmt::{symbol}")
        for arg in ("theFmt", "theFormat", "theMsg"):
            updated = updated.replace(f"fmt::vformat({arg}.get(),", f"fmt::vformat({arg},")
        if updated != original:
            path.write_text(updated, encoding="utf-8", errors="surrogateescape")
    cmake = source / "CMakeLists.txt"
    with cmake.open("a", encoding="utf-8") as stream:
        stream.write("\nfind_package(fmt CONFIG REQUIRED)\ntarget_link_libraries(pvz-portable PRIVATE fmt::fmt)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--v8", action="store_true")
    parser.add_argument("--v9", action="store_true")
    parser.add_argument("--v11", action="store_true")
    parser.add_argument("--v12", action="store_true")
    parser.add_argument("--v13", action="store_true")
    parser.add_argument("--v14", action="store_true")
    parser.add_argument("--v15", action="store_true")
    parser.add_argument("--v17", action="store_true")
    parser.add_argument("--v17-1", action="store_true")
    parser.add_argument("--v17-5", action="store_true")
    parser.add_argument("--linux-fmt-compat", action="store_true")
    args = parser.parse_args()
    source = prepare(args.stock, args.v8, args.v9, args.v11, args.v12, args.v13, args.v14, args.v15,
                     args.v17, args.v17_1, args.v17_5)
    if args.linux_fmt_compat:
        use_linux_fmt(source)
    print(source)
