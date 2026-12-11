// SPDX-License-Identifier: LGPL-3.0-or-later
// Local observation/control for a separately built PvZ-Portable instance.

#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <poll.h>
#endif
#include "PvzRlSettings.h"
#include "Lawn/Coin.h"
#include "PvzRlPool.inc"
#include "PvzRlMechanism.inc"

namespace
{
using BridgeClock = std::chrono::steady_clock;

struct PvzRlAdvance
{
    std::uint64_t frames = 0;
    unsigned int updates = 0;
    std::int64_t nanoseconds = 0;
    const char* stop = "none";
};

const char* PvzRlScene(GameScenes scene)
{
    switch (scene)
    {
        case GameScenes::SCENE_LOADING: return "loading";
        case GameScenes::SCENE_MENU: return "menu";
        case GameScenes::SCENE_LEVEL_INTRO: return "intro";
        case GameScenes::SCENE_PLAYING: return "playing";
        case GameScenes::SCENE_ZOMBIES_WON: return "lost";
        case GameScenes::SCENE_AWARD: return "award";
        default: return "other";
    }
}

bool PvzRlTerminal(const LawnApp& app)
{
    return app.mGameScene == GameScenes::SCENE_ZOMBIES_WON ||
        (app.mAwardScreen && app.mAwardScreen->mAwardType == AwardType::AWARD_FORLEVEL);
}

bool PvzRlPlaying(const LawnApp& app)
{
    return app.mGameScene == GameScenes::SCENE_PLAYING && app.mBoard;
}

void PvzRlReply(LawnApp& app, const char* error, const PvzRlAdvance& advance)
{
    std::ostringstream out;
    const bool ready = app.mLoadingThreadCompleted && (!app.mTitleScreen || app.mTitleScreen->mLoadingThreadComplete);
    out << "@PVZ_RL " << "{\"scene\":\"" << PvzRlScene(app.mGameScene) << "\",\"app_tick\":" << app.mAppCounter
        << ",\"mode\":" << static_cast<int>(app.mGameMode)
        << ",\"battle_tick\":" << PvzRl::battleFrames
        << ",\"window_hidden\":" << ((SDL_GetWindowFlags(app.mWindow.get()) & SDL_WINDOW_HIDDEN) ? "true" : "false")
        << ",\"draw\":" << (PvzRl::Draw() ? "true" : "false")
        << ",\"advanced\":" << advance.frames << ",\"app_updates\":" << advance.updates
        << ",\"engine_ns\":" << advance.nanoseconds << ",\"stop\":\"" << advance.stop << '"'
        << ",\"ready\":" << (ready ? "true" : "false")
        << ",\"terminated\":" << (PvzRlTerminal(app) ? "true" : "false")
        << ",\"has_profile\":" << (app.mPlayerInfo ? "true" : "false")
        << ",\"profile_prompt\":" << (app.GetDialog(Dialogs::DIALOG_CREATEUSER) ? "true" : "false")
        << ",\"width\":" << app.mWidth << ",\"height\":" << app.mHeight;
    if (app.mGameSelector && app.mPlayerInfo && app.GetDialogCount() == 0)
    {
        const auto* button = app.mGameSelector->mAdventureButton;
        if (button->mMouseVisible)
            out << ",\"adventure_button\":[" << app.mGameSelector->mX + button->mX + button->mWidth / 2
                << ',' << app.mGameSelector->mY + button->mY + button->mHeight / 2 << ']';
    }
    if (auto* board = app.mBoard)
    {
        out << ",\"board\":{\"tick\":" << board->mMainCounter << ",\"sun\":" << board->mSunMoney
            << ",\"wave\":" << board->mCurrentWave << ",\"plants\":" << board->mPlants.mSize
            << ",\"zombies\":" << board->mZombies.mSize << ",\"paused\":"
            << (board->mPaused ? "true" : "false") << ",\"enemies\":[";
        const char* separator = "";
        for (auto* zombie : board->mZombies)
        {
            if (zombie->mDead)
                continue;
            out << separator << '[' << zombie->mRow << ',' << zombie->mPosX << ',' << zombie->mBodyHealth << ']';
            separator = ",";
        }
        out << "],\"pickups\":[";
        separator = "";
        for (auto* coin : board->mCoins)
        {
            if (coin->mDead || coin->mIsBeingCollected)
                continue;
            out << separator << '[' << static_cast<int>(coin->mType) << ','
                << static_cast<int>(coin->mPosX) + coin->mWidth / 2 << ','
                << static_cast<int>(coin->mPosY) + coin->mHeight / 2 << ']';
            separator = ",";
        }
        out << ']';
        if (PvzRlPoolMode(app))
            PvzRlPoolBoard(out, *board);
        out << '}';
    }
    else
        out << ",\"board\":null";
    if (PvzRlPoolMode(app) && app.mBoard)
        PvzRlPoolState(out, app);
    if (PvzRl::research && app.mBoard)
        LabState(out, *app.mBoard);
    if (PvzRl::Studio())
    {
        out << ",\"rendered\":" << app.mDrawCount << ",\"native_input\":[";
        const char* separator = "";
        auto& events = PvzRl::StudioEvents();
        for (const auto& event : events)
        {
            out << separator << "[\"" << event.kind << "\"," << event.x << ',' << event.y << ',' << event.button << ']';
            separator = ",";
        }
        events.clear();
        out << ']';
    }
    if (error)
        out << ",\"error\":\"" << error << '"';
    out << "}\n";
    const auto line = std::move(out).str();
    if (std::fwrite(line.data(), 1, line.size(), stdout) != line.size() || std::fflush(stdout) != 0)
        throw std::runtime_error("Could not write the bridge response");
}

const char* PvzRlInput(LawnApp& app, const std::string& operation, std::istringstream& command, const auto& cleanup)
{
    if (PvzRl::Studio() && operation == "studio_manual")
    {
        int enabled;
        if (!(command >> enabled) || (enabled != 0 && enabled != 1))
            return "Manual state must be 0 or 1";
        PvzRl::studioManual = enabled != 0 && !PvzRlTerminal(app);
    }
    else if (PvzRl::Studio() && operation == "studio_pointer")
    {
        std::string kind;
        int x, y, button;
        if (!(command >> kind >> x >> y >> button) || x < -32768 || x > 32767 || y < -32768 || y > 32767 ||
            (kind != "move" && kind != "down" && kind != "up") ||
            (button != -2 && button != -1 && button != 0 && button != 1 && button != 2 && button != 3) ||
            ((kind == "move") != (button == 0)))
            return "Invalid studio pointer event";
        app.mWidgetManager->MouseMove(x, y);
        if (kind == "down")
            app.mWidgetManager->MouseDown(x, y, button);
        else if (kind == "up")
            app.mWidgetManager->MouseUp(x, y, button);
    }
    else if (operation == "click")
    {
        int x, y;
        if (!(command >> x >> y) || x < 0 || y < 0 || x >= app.mWidth || y >= app.mHeight)
            return "Coordinates are outside the game area";
        app.mWidgetManager->MouseMove(x, y);
        app.mWidgetManager->MouseDown(x, y, 1);
        app.mWidgetManager->MouseUp(x, y, 1);
    }
    else if (operation == "text")
    {
        std::string text;
        std::getline(command >> std::ws, text);
        if (text.empty() || text.size() > 32 || text.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ") != std::string::npos)
            return "Expected 1 to 32 ASCII letters, digits or spaces";
        app.mWidgetManager->KeyText(text);
    }
    else if (operation == "key")
    {
        std::string name;
        command >> name;
        if (name != "enter" && name != "escape")
            return "Expected enter or escape";
        auto key = name == "enter" ? Sexy::KEYCODE_RETURN : Sexy::KEYCODE_ESCAPE;
        app.mWidgetManager->KeyDown(key);
        app.mWidgetManager->KeyUp(key);
    }
    else if (const auto* error = operation.starts_with("lab_") ? LabInput(app, operation, command)
                                                             : PvzRlPoolInput(app, operation, command))
        return error;
    cleanup();
    return nullptr;
}

PvzRlAdvance PvzRlRunFrames(LawnApp& app, unsigned int count, bool ui, const auto& tick)
{
    const auto begin = BridgeClock::now();
    const auto scene = app.mGameScene;
    const auto mode = app.mGameMode;
    auto* const board = app.mBoard;
    const auto first = PvzRl::battleFrames;
    const bool animateChooser = ui && PvzRl::Studio() && PvzRlPoolChoosing(app);
    PvzRlAdvance result;
    for (;;)
    {
        if (app.mShutdown || PvzRlTerminal(app))
        {
            result.stop = "terminal";
            break;
        }
        if (app.mGameScene != scene || app.mGameMode != mode || app.mBoard != board ||
            (ui ? PvzRlPlaying(app) || (!animateChooser && PvzRlPoolChoosing(app)) : !PvzRlPlaying(app)))
        {
            result.stop = "phase";
            break;
        }
        if ((ui ? result.updates : result.frames) == count)
        {
            result.stop = "limit";
            break;
        }
        if (!ui && board->mPaused)
        {
            result.stop = "paused";
            break;
        }
        const auto before = PvzRl::battleFrames;
        const auto beforeApp = app.mAppCounter;
        tick();
        if (!ui && PvzRl::research && app.mBoard == board && PvzRl::battleFrames != before)
            LabTick(*board);
        result.frames = PvzRl::battleFrames - first;
        result.updates += app.mAppCounter - beforeApp;
        if ((!ui && before == PvzRl::battleFrames && app.mGameScene == scene && app.mBoard == board) ||
            (beforeApp == app.mAppCounter && !app.mShutdown))
        {
            result.stop = "no_progress";
            break;
        }
    }
    result.nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(BridgeClock::now() - begin).count();
    return result;
}

bool PvzRlUpdate(LawnApp& app, const auto& tick, const auto& cleanup, const auto& pump)
{
    if (PvzRl::Hidden())
    {
        if (!(SDL_GetWindowFlags(app.mWindow.get()) & SDL_WINDOW_HIDDEN))
            throw std::runtime_error("Controlled window was not created hidden");
        SDL_PumpEvents();
        SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
    }
    else if (PvzRl::Studio())
    {
        for (int batch = 0; batch < 64 && pump(); ++batch) {}
        cleanup();
    }
    else
        pump();

    if (PvzRl::Studio() && app.mCloseRequest)
    {
        app.Shutdown();
        return false;
    }

    static bool initialized = false;
    if (!initialized)
    {
        // In stock mode the first splash draw unlocks the loading update.
        if (app.mTitleScreen)
            app.mTitleScreen->mDrawnYet = true;
        tick();
        if (PvzRl::Studio() && PvzRl::Draw() && !app.mShutdown)
            app.DrawDirtyStuff();
        initialized = app.mLoaded && (!app.mTitleScreen || app.mTitleScreen->mLoadingThreadComplete);
        if (!initialized)
        {
            if (app.mLoadingThreadStarted)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return !app.mShutdown;
        }
        const auto* seed = std::getenv("PVZ_RL_SEED");
        if (seed)
        {
            app.mRandSeed = static_cast<std::uint32_t>(std::strtoul(seed, nullptr, 10));
            app.mAppRandSeed = app.mRandSeed;
            Sexy::SRand(app.mRandSeed);
            std::srand(app.mRandSeed);
        }
    }

    if (app.mShutdown)
        return false;
    // The hidden engine blocks without ticking. A visible window still pumps
    // window events while waiting for a command from its Python controller.
    if (!PvzRl::Hidden())
    {
#ifdef _WIN32
        DWORD available = 0;
        if (!PeekNamedPipe(GetStdHandle(STD_INPUT_HANDLE), nullptr, 0, nullptr, &available, nullptr))
        {
            app.Shutdown();
            return false;
        }
        if (!available)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            return true;
        }
#else
        pollfd input{0, POLLIN, 0};
        if (poll(&input, 1, 8) <= 0)
            return true;
#endif
    }
    std::string line;
    if (!std::getline(std::cin, line))
    {
        app.Shutdown();
        return false;
    }

    std::istringstream command(line);
    std::string operation;
    command >> operation;
    PvzRlAdvance advance;
    const char* error = nullptr;
    if (operation == "advance" || operation == "advance_ui" || operation == "step")
    {
        unsigned int count;
        if (!(command >> count) || count < 1 || count > 20000)
            error = "Advance expects 1 to 20000 frames";
        else if (operation == "step" && PvzRlPlaying(app) && !PvzRlTerminal(app))
        {
            std::string action;
            command >> action;
            auto* const board = app.mBoard;
            error = PvzRlInput(app, action, command, cleanup);
            if (!error)
            {
                if (app.mBoard != board)
                    advance.stop = "phase";
                else
                    advance = PvzRlRunFrames(app, count, false, tick);
            }
        }
        else
            advance = PvzRlRunFrames(app, count, operation == "advance_ui", tick);
    }
    else if (operation == "studio_draw" && PvzRl::Studio())
    {
        int enabled;
        if (!(command >> enabled) || (enabled != 0 && enabled != 1))
            error = "studio_draw expects 0 or 1";
        else
        {
            PvzRl::studioDraw = enabled != 0;
            if (enabled)
                app.mWidgetManager->MarkAllDirty();
        }
    }
    else if (operation != "observe" && operation != "quit")
        error = PvzRlInput(app, operation, command, cleanup);

    if (PvzRl::Studio() && PvzRlPoolMode(app) && app.mBoard)
    {
        if (PvzRlTerminal(app))
            PvzRl::studioManual = false;
        // The panel owns session controls. Stock dialogs rely on a synchronous app loop.
        app.mBoard->mMenuButton->mBtnNoDraw = true;
        if (auto* chooser = app.mSeedChooserScreen.get())
        {
            chooser->mMenuButton->mBtnNoDraw = true;
            chooser->mAlmanacButton->mBtnNoDraw = true;
            chooser->mStoreButton->mBtnNoDraw = true;
        }
    }
    if (!PvzRl::Hidden() || (PvzRl::Studio() && PvzRl::Draw()))
        app.DrawDirtyStuff();
    PvzRlReply(app, error, advance);
    if (operation == "quit")
        app.Shutdown();
    return !app.mShutdown;
}
} // namespace
