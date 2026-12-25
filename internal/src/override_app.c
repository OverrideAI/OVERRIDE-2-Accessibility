/*
 * OVERRIDE-2 - Accessibility Suite (v0.3)
 * =======================================
 * Standalone Windows 10/11 application (zero console window, single .exe).
 *
 * Architecture:
 *   - Hardware-isolated Raw Input (WM_INPUT / RIDEV_INPUTSINK) for mouse deltas:
 *     100% immune to SetCursorPos feedback loops and DPI coordinate drift!
 *   - On-demand WH_MOUSE_LL hook: ONLY installed while stabilization or demo is ON.
 *     Zero hooks when OFF or on startup.
 *   - 5-block OVERRIDE-2 Zero-Backprop C11/AVX2 engine (Mellisuga v0.3) with
 *     embedded weights and hard radial safety bounds.
 *
 * Global Shortcuts:
 *   F9  - Toggle Mellisuga ON / OFF
 *   F6  - Toggle Demo Tremor ON / OFF
 *   F10 - Quit safely & release all hooks
 */

#ifndef _WIN32
#error "override_app.c targets Windows 10/11 (Win32 GUI + Raw Input + WH_MOUSE_LL)."
#endif

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <mmsystem.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "mellisuga_core.h"
#include "mellisuga_weights.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef HID_USAGE_PAGE_GENERIC
#define HID_USAGE_PAGE_GENERIC  ((USHORT)0x01)
#endif
#ifndef HID_USAGE_GENERIC_MOUSE
#define HID_USAGE_GENERIC_MOUSE ((USHORT)0x02)
#endif

/* ============================================================================
 * Constants, IDs & Window Messages
 * ============================================================================ */

#define WND_CLASS_NAME  L"OVERRIDE2_Suite_MainWindow_v03"
#define MUTEX_NAME      L"Local\\OVERRIDE2_Suite_SingleInstance_v03"

#define WM_TRAY_ICON    (WM_USER + 10)
#define WM_SUITE_SHOW   (WM_USER + 42)

#define TIMER_UI_ID     1
#define TRAY_ICON_ID    100

/* Global Hotkeys */
enum {
    HK_TOGGLE_STAB = 1,
    HK_TOGGLE_DEMO = 2,
    HK_QUIT_APP    = 3
};

/* Navigation Pages */
enum {
    TAB_HAND   = 0,
    TAB_SCREEN = 1,
    TAB_VOICE  = 2
};

/* Strength Presets */
enum {
    STRENGTH_GENTLE   = 0,
    STRENGTH_BALANCED = 1,
    STRENGTH_STRONG   = 2
};

/* UI & Tray Command IDs */
enum {
    CMD_TAB_HAND         = 1001,
    CMD_TAB_SCREEN       = 1002,
    CMD_TAB_VOICE        = 1003,
    CMD_TOGGLE_STAB      = 1010,
    CMD_STRENGTH_GENTLE  = 1020,
    CMD_STRENGTH_BAL     = 1021,
    CMD_STRENGTH_STRONG  = 1022,
    CMD_TOGGLE_CLICK     = 1030,
    CMD_RESET_LEARN      = 1031,
    CMD_SAVE_PROFILE     = 1040,
    CMD_TOGGLE_DEMO      = 1041,
    CMD_SHOW_WINDOW      = 1050,
    CMD_HIDE_TRAY        = 1051,
    CMD_QUIT_APP         = 1099
};

/* ============================================================================
 * Helpers & DPI Scaling
 * ============================================================================ */

static void copy_w(wchar_t *dst, size_t cap, const wchar_t *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = L'\0'; return; }
    size_t i = 0;
    for (; i + 1 < cap && src[i] != L'\0'; ++i) dst[i] = src[i];
    dst[i] = L'\0';
}

static void fmt_w(wchar_t *dst, size_t cap, const wchar_t *fmt, ...) {
    if (!dst || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
#if defined(_MSC_VER) || defined(__MINGW32__) || defined(__MINGW64__)
    _vsnwprintf(dst, cap - 1, fmt, ap);
#else
    vswprintf(dst, cap, fmt, ap);
#endif
    va_end(ap);
    dst[cap - 1] = L'\0';
}

static inline float clampf_val(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static int g_dpi = 96;
static inline int sc(int px) {
    return (int)((px * g_dpi + 48) / 96);
}

static void enable_dpi_awareness(void) {
    typedef BOOL (WINAPI *SetDpiCtxFn)(HANDLE);
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    if (u32) {
        SetDpiCtxFn fn = (SetDpiCtxFn)GetProcAddress(u32, "SetProcessDpiAwarenessContext");
        if (fn && fn((HANDLE)(intptr_t)-4)) return; /* PER_MONITOR_AWARE_V2 */
    }
    SetProcessDPIAware();
}

static float query_windows_mouse_multiplier(void) {
    /* Exact Windows SPI_GETMOUSESPEED (1..20) linear sensitivity table */
    static const float table[21] = {
        1.0f,
        0.03125f, 0.0625f, 0.125f, 0.25f, 0.375f,
        0.50f,    0.625f,  0.75f,  0.875f, 1.00f,
        1.25f,    1.50f,   1.75f,  2.00f,  2.25f,
        2.50f,    2.75f,   3.00f,  3.25f,  3.50f
    };
    int spd = 10;
    if (SystemParametersInfoW(SPI_GETMOUSESPEED, 0, &spd, 0)) {
        if (spd < 1) spd = 1;
        if (spd > 20) spd = 20;
    }
    return table[spd];
}

static void build_profile_path(char *out_path, size_t cap) {
    char appdata[MAX_PATH];
    DWORD len = GetEnvironmentVariableA("APPDATA", appdata, MAX_PATH);
    if (len > 0 && len < MAX_PATH - 48) {
        char dir[MAX_PATH];
        snprintf(dir, sizeof(dir), "%s\\OVERRIDE-2", appdata);
        CreateDirectoryA(dir, NULL);
        snprintf(out_path, cap, "%s\\mellisuga_profile.bin", dir);
    } else {
        snprintf(out_path, cap, "mellisuga_profile.bin");
    }
}

/* ============================================================================
 * Shared Engine State (Protected by g_lock)
 * ============================================================================ */

static CRITICAL_SECTION g_lock;
static volatile LONG    g_running = 1;
static HWND             g_hwnd = NULL;
static HINSTANCE        g_hinst = NULL;
static HHOOK            g_mouse_hook = NULL;
static HANDLE           g_worker_thread = NULL;

static MellisugaEngine *g_eng = NULL;
static char             g_profile_path[MAX_PATH];

/* Virtual desktop bounds (multi-monitor safe) */
static int   g_vscr_x = 0, g_vscr_y = 0, g_vscr_w = 1920, g_vscr_h = 1080;

/* Hardware Raw Input state (ZERO feedback from SetCursorPos!) */
static volatile LONG g_raw_mouse_seen = 0;
static float g_mouse_sens = 1.0f;
static float g_phys_x = 960.0f, g_phys_y = 540.0f;
static int   g_last_sent_x = -99999, g_last_sent_y = -99999;

/* User-facing controls (ALWAYS starts OFF on launch -> safe by design!) */
static int   g_active_tab     = TAB_HAND;
static int   g_enabled        = 0; /* OFF by default! */
static int   g_strength_idx   = STRENGTH_BALANCED;
static int   g_steady_click   = 1;
static int   g_demo_on        = 0; /* Tremor simulator OFF by default! */

/* Thread-safe worker requests */
static int   g_reset_all_req   = 0;
static int   g_reset_trans_req = 0;
static int   g_save_prof_req   = 0;

/* Click events */
static int   g_real_click_pending  = 0;
static int   g_demo_jerk_active    = 0;
static int   g_demo_jerk_step      = 0;
static int   g_demo_lbtn_up_pend   = 0;

/* Status & feedback */
static MellisugaStats g_cached_stats;
static int            g_profile_loaded = 0;
static wchar_t        g_notice_msg[128] = L"";
static uint64_t       g_notice_until = 0;

/* Tray & GDI resources */
static HICON g_ico_on   = NULL;
static HICON g_ico_demo = NULL;
static HICON g_ico_off  = NULL;
static int   g_last_tray_kind = -1;
static int   g_balloon_shown  = 0;

static HFONT g_f_brand = NULL;
static HFONT g_f_h1    = NULL;
static HFONT g_f_h2    = NULL;
static HFONT g_f_body  = NULL;
static HFONT g_f_btn   = NULL;
static HFONT g_f_cap   = NULL;
static HFONT g_f_small = NULL;

typedef struct {
    int  cmd_id;
    RECT rc;
    int  enabled;
} HitZone;

#define MAX_HITS 20
static HitZone g_hits[MAX_HITS];
static int     g_hit_count = 0;
static int     g_hover_cmd = 0;
static int     g_tracking_mouse = 0;

static float strength_index_to_float(int idx) {
    if (idx == STRENGTH_GENTLE)   return 0.65f;
    if (idx == STRENGTH_BALANCED) return 0.88f;
    return 1.00f;
}

static void refresh_virtual_screen(void) {
    g_vscr_x = GetSystemMetrics(SM_XVIRTUALSCREEN);
    g_vscr_y = GetSystemMetrics(SM_YVIRTUALSCREEN);
    g_vscr_w = GetSystemMetrics(SM_CXVIRTUALSCREEN);
    g_vscr_h = GetSystemMetrics(SM_CYVIRTUALSCREEN);
    if (g_vscr_w <= 0) g_vscr_w = GetSystemMetrics(SM_CXSCREEN);
    if (g_vscr_h <= 0) g_vscr_h = GetSystemMetrics(SM_CYSCREEN);
}

static void show_notice(const wchar_t *msg) {
    copy_w(g_notice_msg, 128, msg);
    g_notice_until = GetTickCount64() + 3400;
}

/* ============================================================================
 * Programmatic 32x32 Minimalist Badge Icon (Braun-style tactile dot)
 * ============================================================================ */

static HICON create_badge_icon(uint8_t r, uint8_t g, uint8_t b) {
    const int W = 32, H = 32;
    BITMAPINFO bi;
    memset(&bi, 0, sizeof(bi));
    bi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth       = W;
    bi.bmiHeader.biHeight      = -H;
    bi.bmiHeader.biPlanes      = 1;
    bi.bmiHeader.biBitCount    = 32;
    bi.bmiHeader.biCompression = BI_RGB;

    uint32_t *bits = NULL;
    HDC hdc = GetDC(NULL);
    HBITMAP hColor = CreateDIBSection(hdc, &bi, DIB_RGB_COLORS, (void **)&bits, NULL, 0);
    ReleaseDC(NULL, hdc);
    if (!hColor || !bits) return LoadIconW(NULL, IDI_APPLICATION);

    uint8_t mask_bits[32 * 4];
    memset(mask_bits, 0xFF, sizeof(mask_bits));

    const float cx = 15.5f, cy = 15.5f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = (float)x - cx;
            float dy = (float)y - cy;
            float dist = sqrtf(dx * dx + dy * dy);
            uint8_t pr = 0, pg = 0, pb = 0, pa = 0;

            if (dist <= 14.2f) {
                pa = (dist > 13.0f) ? (uint8_t)((14.2f - dist) / 1.2f * 255.0f) : 255;
                if (dist > 11.2f) {
                    /* Clean warm-ivory outer bezel */
                    pr = 244; pg = 241; pb = 234;
                } else if (dist > 5.0f) {
                    /* Solid tactile status body */
                    pr = r; pg = g; pb = b;
                } else {
                    /* Crisp white steady center point */
                    pr = 255; pg = 255; pb = 255;
                }
                if (pa > 64) {
                    mask_bits[y * 4 + (x >> 3)] &= (uint8_t)~(0x80u >> (x & 7));
                }
            }
            uint32_t ar = ((uint32_t)pr * pa) / 255u;
            uint32_t ag = ((uint32_t)pg * pa) / 255u;
            uint32_t ab = ((uint32_t)pb * pa) / 255u;
            bits[y * W + x] = ((uint32_t)pa << 24) | (ar << 16) | (ag << 8) | ab;
        }
    }

    HBITMAP hMask = CreateBitmap(W, H, 1, 1, mask_bits);
    ICONINFO ii;
    memset(&ii, 0, sizeof(ii));
    ii.fIcon    = TRUE;
    ii.hbmMask  = hMask;
    ii.hbmColor = hColor;
    HICON hIcon = CreateIconIndirect(&ii);

    DeleteObject(hColor);
    DeleteObject(hMask);
    return hIcon ? hIcon : LoadIconW(NULL, IDI_APPLICATION);
}

static void update_tray_icon(int add_new, int show_balloon) {
    if (!g_hwnd) return;
    int en, demo;
    EnterCriticalSection(&g_lock);
    en = g_enabled;
    demo = g_demo_on;
    LeaveCriticalSection(&g_lock);

    int kind = demo ? 1 : (en ? 0 : 2);
    if (!add_new && !show_balloon && kind == g_last_tray_kind) return;
    g_last_tray_kind = kind;

    NOTIFYICONDATAW nid;
    memset(&nid, 0, sizeof(nid));
    nid.cbSize = sizeof(NOTIFYICONDATAW);
    nid.hWnd   = g_hwnd;
    nid.uID    = TRAY_ICON_ID;
    nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    nid.uCallbackMessage = WM_TRAY_ICON;
    nid.hIcon  = (kind == 1) ? g_ico_demo : ((kind == 0) ? g_ico_on : g_ico_off);

    if (demo && en) {
        copy_w(nid.szTip, 128, L"OVERRIDE - Demo Active (Mellisuga ON)");
    } else if (demo) {
        copy_w(nid.szTip, 128, L"OVERRIDE - Demo Active (Unfiltered Tremor)");
    } else if (en) {
        copy_w(nid.szTip, 128, L"OVERRIDE - Mellisuga is ON (F9 to pause)");
    } else {
        copy_w(nid.szTip, 128, L"OVERRIDE - Ready (OFF)");
    }

    if (show_balloon) {
        nid.uFlags |= NIF_INFO;
        nid.dwInfoFlags = NIIF_INFO;
        copy_w(nid.szInfoTitle, 64, L"OVERRIDE is running in the tray");
        copy_w(nid.szInfo, 256,
               L"Click the icon near the clock to reopen, press F9 to toggle ON/OFF, or F10 to quit.");
    }

    Shell_NotifyIconW(add_new ? NIM_ADD : NIM_MODIFY, &nid);
}

static void remove_tray_icon(void) {
    if (!g_hwnd) return;
    NOTIFYICONDATAW nid;
    memset(&nid, 0, sizeof(nid));
    nid.cbSize = sizeof(NOTIFYICONDATAW);
    nid.hWnd   = g_hwnd;
    nid.uID    = TRAY_ICON_ID;
    Shell_NotifyIconW(NIM_DELETE, &nid);
}

/* ============================================================================
 * ZERO-FEEDBACK Mouse Interception (WM_INPUT deltas + On-Demand WH_MOUSE_LL)
 * ============================================================================ */

static void inject_left_button(DWORD flags) {
    INPUT inp;
    memset(&inp, 0, sizeof(inp));
    inp.type = INPUT_MOUSE;
    inp.mi.dwFlags = flags;
    SendInput(1, &inp, sizeof(INPUT));
}

static LRESULT CALLBACK LowLevelMouseProc(int nCode, WPARAM wParam, LPARAM lParam) {
    if (nCode == HC_ACTION) {
        const MSLLHOOKSTRUCT *ms = (const MSLLHOOKSTRUCT *)lParam;

        /* Never intercept injected events (e.g. demo click release) */
        if ((ms->flags & LLMHF_INJECTED) != 0) {
            return CallNextHookEx(g_mouse_hook, nCode, wParam, lParam);
        }

        if (wParam == WM_MOUSEMOVE) {
            /*
             * CRITICAL FIX: NEVER compute dx = ms->pt.x - g_last_os_x!
             * Physical movement comes strictly from WM_INPUT (hardware sensor deltas),
             * which is 100% immune to SetCursorPos(). We simply swallow raw OS movement
             * when Raw Input is active so SetCursorPos() owns the stabilized cursor cleanly.
             */
            if (InterlockedCompareExchange(&g_raw_mouse_seen, 1, 1) == 1) {
                return 1; /* Swallow raw move -> zero feedback loop! */
            }
            /* Fallback if user is on an exotic virtual device with no Raw Input: never freeze */
            EnterCriticalSection(&g_lock);
            g_phys_x = (float)ms->pt.x;
            g_phys_y = (float)ms->pt.y;
            LeaveCriticalSection(&g_lock);
            return CallNextHookEx(g_mouse_hook, nCode, wParam, lParam);
        } else if (wParam == WM_LBUTTONDOWN) {
            int swallow = 0;
            EnterCriticalSection(&g_lock);
            if (g_demo_on) {
                if (!g_demo_jerk_active) {
                    g_demo_jerk_active = 1;
                    g_demo_jerk_step = 0;
                    g_demo_lbtn_up_pend = 0;
                    swallow = 1;
                }
            } else {
                /* Real accessibility mode: 0.0 ms click delay! Pass click straight through */
                g_real_click_pending = 1;
            }
            LeaveCriticalSection(&g_lock);
            if (swallow) return 1;
        } else if (wParam == WM_LBUTTONUP) {
            int swallow = 0;
            EnterCriticalSection(&g_lock);
            if (g_demo_on && g_demo_jerk_active && g_demo_jerk_step < 25) {
                g_demo_lbtn_up_pend = 1;
                swallow = 1;
            }
            LeaveCriticalSection(&g_lock);
            if (swallow) return 1;
        }
    }
    return CallNextHookEx(g_mouse_hook, nCode, wParam, lParam);
}

/* Install or uninstall WH_MOUSE_LL strictly on demand (always called on UI thread!) */
static void sync_mouse_hook_state(void) {
    int need_hook;
    EnterCriticalSection(&g_lock);
    need_hook = (g_enabled || g_demo_on) ? 1 : 0;
    LeaveCriticalSection(&g_lock);

    if (need_hook && !g_mouse_hook) {
        POINT pt;
        GetCursorPos(&pt);
        EnterCriticalSection(&g_lock);
        g_mouse_sens  = query_windows_mouse_multiplier();
        g_phys_x      = (float)pt.x;
        g_phys_y      = (float)pt.y;
        g_last_sent_x = pt.x;
        g_last_sent_y = pt.y;
        g_reset_trans_req = 1;
        LeaveCriticalSection(&g_lock);

        g_mouse_hook = SetWindowsHookExW(WH_MOUSE_LL, LowLevelMouseProc, g_hinst, 0);
    } else if (!need_hook && g_mouse_hook) {
        UnhookWindowsHookEx(g_mouse_hook);
        g_mouse_hook = NULL;
    }
}

static void handle_raw_input(LPARAM lParam) {
    UINT sz = 0;
    GetRawInputData((HRAWINPUT)lParam, RID_INPUT, NULL, &sz, sizeof(RAWINPUTHEADER));
    if (sz == 0 || sz > 256) return;

    BYTE buf[256];
    if (GetRawInputData((HRAWINPUT)lParam, RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) != sz) {
        return;
    }

    const RAWINPUT *raw = (const RAWINPUT *)buf;
    if (raw->header.dwType != RIM_TYPEMOUSE) return;

    const RAWMOUSE *rm = &raw->data.mouse;
    LONG lx = rm->lLastX;
    LONG ly = rm->lLastY;
    if (lx == 0 && ly == 0) return;

    /* Confirm physical mouse Raw Input is live */
    InterlockedExchange(&g_raw_mouse_seen, 1);

    EnterCriticalSection(&g_lock);
    if (g_enabled || g_demo_on) {
        if ((rm->usFlags & MOUSE_MOVE_ABSOLUTE) != 0) {
            /* Absolute pointer (tablet / VM / RDP) */
            float ax = (float)g_vscr_x + ((float)lx / 65535.0f) * (float)(g_vscr_w - 1);
            float ay = (float)g_vscr_y + ((float)ly / 65535.0f) * (float)(g_vscr_h - 1);
            g_phys_x = clampf_val(ax, (float)g_vscr_x, (float)(g_vscr_x + g_vscr_w - 1));
            g_phys_y = clampf_val(ay, (float)g_vscr_y, (float)(g_vscr_y + g_vscr_h - 1));
        } else {
            /* Standard relative hardware mouse delta (100% feedback-free!) */
            g_phys_x = clampf_val(g_phys_x + (float)lx * g_mouse_sens,
                                  (float)g_vscr_x, (float)(g_vscr_x + g_vscr_w - 1));
            g_phys_y = clampf_val(g_phys_y + (float)ly * g_mouse_sens,
                                  (float)g_vscr_y, (float)(g_vscr_y + g_vscr_h - 1));
        }
    }
    LeaveCriticalSection(&g_lock);
}

/* ============================================================================
 * 500 Hz Real-Time Engine Worker Thread
 * ============================================================================ */

static DWORD WINAPI worker_thread_proc(LPVOID param) {
    (void)param;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    timeBeginPeriod(1);

    LARGE_INTEGER freq_li, now_li;
    QueryPerformanceFrequency(&freq_li);
    const double qpc_to_ms = 1e3 / (double)freq_li.QuadPart;
    const LONGLONG ticks_per_step = freq_li.QuadPart / 500;

    QueryPerformanceCounter(&now_li);
    LONGLONG next_tick = now_li.QuadPart + ticks_per_step;

    double demo_t = 0.0, demo_phase = 0.0;
    float  prev_phys_x = 0.0f, prev_phys_y = 0.0f;
    float  vol_spd_sm = 0.0f;
    int    prev_phys_init = 0;
    const double xy_shift = 62.0 * M_PI / 180.0;
    const float  jerk_dx = (float)cos(38.0 * M_PI / 180.0);
    const float  jerk_dy = (float)sin(38.0 * M_PI / 180.0);

    uint64_t snap_counter = 0;

    while (InterlockedCompareExchange(&g_running, 1, 1) == 1) {
        int en, demo, str_idx, sc_on, reset_all, reset_trans, save_prof, real_click;
        int jerk_act, jerk_step, lbtn_up_pend;
        float px, py;

        EnterCriticalSection(&g_lock);
        en          = g_enabled;
        demo        = g_demo_on;
        str_idx     = g_strength_idx;
        sc_on       = g_steady_click;
        px          = g_phys_x;
        py          = g_phys_y;
        reset_all   = g_reset_all_req;      g_reset_all_req = 0;
        reset_trans = g_reset_trans_req;    g_reset_trans_req = 0;
        save_prof   = g_save_prof_req;      g_save_prof_req = 0;
        real_click  = g_real_click_pending; g_real_click_pending = 0;
        jerk_act    = g_demo_jerk_active;
        jerk_step   = g_demo_jerk_step;
        lbtn_up_pend = g_demo_lbtn_up_pend;
        LeaveCriticalSection(&g_lock);

        if (reset_all) {
            mellisuga_reset(g_eng, 0, 0);
        } else if (reset_trans) {
            mellisuga_reset(g_eng, 1, 1);
        }

        if (save_prof) {
            int ok = (mellisuga_save_profile(g_eng, g_profile_path) == 0);
            EnterCriticalSection(&g_lock);
            if (ok) {
                g_profile_loaded = 1;
                show_notice(L"Personal profile saved. It will load automatically next time.");
            } else {
                show_notice(L"Could not save profile file.");
            }
            LeaveCriticalSection(&g_lock);
        }

        mellisuga_set_strength(g_eng, strength_index_to_float(str_idx));
        mellisuga_set_steady_click(g_eng, sc_on);

        /* Idle completely (zero CPU!) when both Stabilization and Demo are OFF */
        if (!en && !demo) {
            prev_phys_init = 0;
            Sleep(15);
            QueryPerformanceCounter(&now_li);
            next_tick = now_li.QuadPart + ticks_per_step;
            continue;
        }

        /* High-precision 500 Hz pacing */
        QueryPerformanceCounter(&now_li);
        LONGLONG rem = next_tick - now_li.QuadPart;
        if (rem > 0) {
            double rem_ms = (double)rem * qpc_to_ms;
            if (rem_ms > 1.3) Sleep(1);
            for (;;) {
                QueryPerformanceCounter(&now_li);
                if (now_li.QuadPart >= next_tick) break;
                YieldProcessor();
            }
        }
        next_tick += ticks_per_step;
        if (now_li.QuadPart - next_tick > ticks_per_step * 5) {
            next_tick = now_li.QuadPart + ticks_per_step;
        }

        /* Re-read latest physical position right after pacing wait for minimal latency */
        EnterCriticalSection(&g_lock);
        px = g_phys_x;
        py = g_phys_y;
        LeaveCriticalSection(&g_lock);

        float raw_x = px, raw_y = py;
        int fire_demo_click = 0, fire_demo_up = 0;

        /* Optional Tremor Demo Injection (for testing on steady hands) */
        if (demo) {
            if (!prev_phys_init) {
                prev_phys_x = px; prev_phys_y = py;
                vol_spd_sm = 0.0f; prev_phys_init = 1;
            }
            float vx = (px - prev_phys_x) * MEL_FS;
            float vy = (py - prev_phys_y) * MEL_FS;
            prev_phys_x = px; prev_phys_y = py;
            float spd = sqrtf(vx * vx + vy * vy);
            vol_spd_sm = 0.05f * spd + 0.95f * vol_spd_sm;
            float aim_factor = expf(-vol_spd_sm / 160.0f);

            double f_inst = 6.75 + 0.28 * sin(2.0 * M_PI * 0.13 * demo_t)
                                 + 0.15 * sin(2.0 * M_PI * 0.29 * demo_t);
            demo_phase += 2.0 * M_PI * f_inst * (double)MEL_DT;
            demo_t += (double)MEL_DT;

            double amp = 11.5 * (1.0 + 0.65 * (double)aim_factor)
                              * (1.0 + 0.14 * sin(2.0 * M_PI * 0.21 * demo_t));
            raw_x += (float)(amp * (cos(demo_phase) + 0.26 * cos(2.0 * demo_phase + 0.45)));
            raw_y += (float)(amp * 0.85 * (cos(demo_phase + xy_shift)
                                           + 0.26 * cos(2.0 * (demo_phase + xy_shift) - 0.30)));

            if (jerk_act) {
                float w = 0.0f;
                if (jerk_step <= 25) {
                    double u = (double)jerk_step / 25.0;
                    w = (float)pow(0.5 * (1.0 - cos(M_PI * u)), 1.35);
                    if (jerk_step == 25) {
                        fire_demo_click = 1;
                        fire_demo_up = lbtn_up_pend;
                    }
                } else {
                    w = expf(-(float)(jerk_step - 25) / 11.0f);
                }
                raw_x += 26.0f * w * jerk_dx;
                raw_y += 26.0f * w * jerk_dy;

                jerk_step++;
                EnterCriticalSection(&g_lock);
                if (jerk_step > 56) {
                    g_demo_jerk_active = 0; g_demo_jerk_step = 0; g_demo_lbtn_up_pend = 0;
                } else {
                    g_demo_jerk_step = jerk_step;
                    if (fire_demo_click) g_demo_lbtn_up_pend = 0;
                }
                LeaveCriticalSection(&g_lock);
            }
        } else {
            prev_phys_init = 0;
        }

        /* Run OVERRIDE-2 Mellisuga Stabilization if ON */
        float out_x = raw_x, out_y = raw_y;
        if (en) {
            mellisuga_step(g_eng, raw_x, raw_y, &out_x, &out_y);
        }

        /* Move OS cursor smoothly ONLY when Raw Input owns movement (or demo is active) */
        if (InterlockedCompareExchange(&g_raw_mouse_seen, 1, 1) == 1 || demo) {
            out_x = clampf_val(out_x, (float)g_vscr_x, (float)(g_vscr_x + g_vscr_w - 1));
            out_y = clampf_val(out_y, (float)g_vscr_y, (float)(g_vscr_y + g_vscr_h - 1));
            int ix = (int)lrintf(out_x);
            int iy = (int)lrintf(out_y);
            if (ix != g_last_sent_x || iy != g_last_sent_y) {
                g_last_sent_x = ix;
                g_last_sent_y = iy;
                SetCursorPos(ix, iy);
            }
        }

        if (fire_demo_click || real_click) {
            if (en) mellisuga_notify_click(g_eng);
            if (fire_demo_click) {
                inject_left_button(MOUSEEVENTF_LEFTDOWN);
                if (fire_demo_up) inject_left_button(MOUSEEVENTF_LEFTUP);
            }
        }

        if ((++snap_counter % 60) == 0) {
            MellisugaStats st;
            mellisuga_get_stats(g_eng, &st);
            EnterCriticalSection(&g_lock);
            g_cached_stats = st;
            LeaveCriticalSection(&g_lock);
        }
    }

    timeEndPeriod(1);
    return 0;
}

/* ============================================================================
 * Command Dispatcher
 * ============================================================================ */

static void show_main_window(void) {
    if (!g_hwnd) return;
    ShowWindow(g_hwnd, SW_SHOW);
    if (IsIconic(g_hwnd)) ShowWindow(g_hwnd, SW_RESTORE);
    SetForegroundWindow(g_hwnd);
    InvalidateRect(g_hwnd, NULL, FALSE);
}

static void hide_to_tray(void) {
    if (!g_hwnd) return;
    ShowWindow(g_hwnd, SW_HIDE);
    if (!g_balloon_shown) {
        g_balloon_shown = 1;
        update_tray_icon(0, 1);
    }
}

static void dispatch_command(int cmd_id) {
    int need_hook_sync = 0;

    EnterCriticalSection(&g_lock);
    switch (cmd_id) {
        case CMD_TAB_HAND:   g_active_tab = TAB_HAND;   break;
        case CMD_TAB_SCREEN: g_active_tab = TAB_SCREEN; break;
        case CMD_TAB_VOICE:  g_active_tab = TAB_VOICE;  break;

        case CMD_TOGGLE_STAB:
            g_enabled = !g_enabled;
            g_reset_trans_req = 1;
            need_hook_sync = 1;
            show_notice(g_enabled
                ? L"Mellisuga is ON. Move naturally - it adapts in 2 seconds."
                : L"Mellisuga is OFF. Your mouse is completely untouched.");
            break;

        case CMD_STRENGTH_GENTLE:
            g_strength_idx = STRENGTH_GENTLE;
            show_notice(L"Strength set to Gentle (light tremor smoothing).");
            break;
        case CMD_STRENGTH_BAL:
            g_strength_idx = STRENGTH_BALANCED;
            show_notice(L"Strength set to Balanced (recommended).");
            break;
        case CMD_STRENGTH_STRONG:
            g_strength_idx = STRENGTH_STRONG;
            show_notice(L"Strength set to Strong (maximum stabilization).");
            break;

        case CMD_TOGGLE_CLICK:
            g_steady_click = !g_steady_click;
            show_notice(g_steady_click
                ? L"Steady Click ON - learns your click motion after 2 clicks."
                : L"Steady Click OFF.");
            break;

        case CMD_RESET_LEARN:
            g_reset_all_req = 1;
            g_profile_loaded = 0;
            show_notice(L"Adaptation reset. Move normally and click twice to re-learn.");
            break;

        case CMD_SAVE_PROFILE:
            g_save_prof_req = 1;
            break;

        case CMD_TOGGLE_DEMO:
            g_demo_on = !g_demo_on;
            g_demo_jerk_active = 0;
            g_demo_jerk_step = 0;
            g_demo_lbtn_up_pend = 0;
            g_reset_all_req = 1;
            need_hook_sync = 1;
            show_notice(g_demo_on
                ? L"Tremor Demo ON - toggle Mellisuga ON/OFF to feel the difference!"
                : L"Tremor Demo OFF.");
            break;

        default:
            break;
    }
    LeaveCriticalSection(&g_lock);

    if (need_hook_sync) sync_mouse_hook_state();

    if (cmd_id == CMD_SHOW_WINDOW) {
        show_main_window();
    } else if (cmd_id == CMD_HIDE_TRAY) {
        hide_to_tray();
    } else if (cmd_id == CMD_QUIT_APP) {
        InterlockedExchange(&g_running, 0);
        if (g_mouse_hook) {
            UnhookWindowsHookEx(g_mouse_hook);
            g_mouse_hook = NULL;
        }
        DestroyWindow(g_hwnd);
        return;
    }

    update_tray_icon(0, 0);
    if (g_hwnd && IsWindowVisible(g_hwnd)) {
        InvalidateRect(g_hwnd, NULL, FALSE);
    }
}

static void show_tray_context_menu(HWND hwnd) {
    int en, demo;
    EnterCriticalSection(&g_lock);
    en = g_enabled; demo = g_demo_on;
    LeaveCriticalSection(&g_lock);

    HMENU menu = CreatePopupMenu();
    if (!menu) return;

    AppendMenuW(menu, MF_STRING, CMD_SHOW_WINDOW, L"Open OVERRIDE");
    SetMenuDefaultItem(menu, CMD_SHOW_WINDOW, FALSE);
    AppendMenuW(menu, MF_SEPARATOR, 0, NULL);

    AppendMenuW(menu, MF_STRING | (en ? MF_CHECKED : 0),
                CMD_TOGGLE_STAB, en ? L"Turn OFF Mellisuga (F9)" : L"Turn ON Mellisuga (F9)");
    AppendMenuW(menu, MF_STRING | (demo ? MF_CHECKED : 0),
                CMD_TOGGLE_DEMO, L"Simulate Hand Tremor Demo (F6)");
    AppendMenuW(menu, MF_SEPARATOR, 0, NULL);

    AppendMenuW(menu, MF_STRING, CMD_QUIT_APP, L"Quit OVERRIDE (F10)");

    POINT pt;
    GetCursorPos(&pt);
    SetForegroundWindow(hwnd);
    TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, NULL);
    PostMessageW(hwnd, WM_NULL, 0, 0);
    DestroyMenu(menu);
}

/* ============================================================================
 * Tactile Scandinavian / Braun Warm-Alabaster Studio Renderer (Zero Flicker)
 * ============================================================================ */

static void add_hit(int cmd_id, RECT rc, int enabled) {
    if (g_hit_count >= MAX_HITS) return;
    g_hits[g_hit_count].cmd_id  = cmd_id;
    g_hits[g_hit_count].rc      = rc;
    g_hits[g_hit_count].enabled = enabled;
    g_hit_count++;
}

static void fill_rect_solid(HDC hdc, RECT rc, COLORREF col) {
    HBRUSH br = CreateSolidBrush(col);
    FillRect(hdc, &rc, br);
    DeleteObject(br);
}

static void draw_round_rect(HDC hdc, RECT rc, int rad, COLORREF fill, COLORREF border, int border_w) {
    HBRUSH br = CreateSolidBrush(fill);
    HPEN   pn = (border_w > 0) ? CreatePen(PS_SOLID, border_w, border) : (HPEN)GetStockObject(NULL_PEN);
    HGDIOBJ oldB = SelectObject(hdc, br);
    HGDIOBJ oldP = SelectObject(hdc, pn);
    RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, rad, rad);
    SelectObject(hdc, oldB);
    SelectObject(hdc, oldP);
    DeleteObject(br);
    if (border_w > 0) DeleteObject(pn);
}

static void draw_circle(HDC hdc, int cx, int cy, int r, COLORREF fill) {
    HBRUSH br = CreateSolidBrush(fill);
    HPEN   pn = (HPEN)GetStockObject(NULL_PEN);
    HGDIOBJ oldB = SelectObject(hdc, br);
    HGDIOBJ oldP = SelectObject(hdc, pn);
    Ellipse(hdc, cx - r, cy - r, cx + r + 1, cy + r + 1);
    SelectObject(hdc, oldB);
    SelectObject(hdc, oldP);
    DeleteObject(br);
}

static void draw_tactile_switch(HDC hdc, int x, int y, int w, int h, int is_on, COLORREF on_col) {
    RECT track = { x, y, x + w, y + h };
    COLORREF tr_bg = is_on ? on_col : RGB(214, 208, 198);
    COLORREF tr_bd = is_on ? on_col : RGB(194, 187, 176);
    draw_round_rect(hdc, track, h, tr_bg, tr_bd, 1);

    int pad = sc(4);
    int knob_d = h - 2 * pad;
    int kx = is_on ? (x + w - pad - knob_d) : (x + pad);
    int ky = y + pad;
    RECT knob = { kx, ky, kx + knob_d, ky + knob_d };
    draw_round_rect(hdc, knob, knob_d, RGB(255, 255, 255), RGB(224, 220, 212), 1);
}

static void draw_text_line(HDC hdc, HFONT f, COLORREF col, RECT rc, const wchar_t *txt, UINT flags) {
    HGDIOBJ oldF = SelectObject(hdc, f);
    SetTextColor(hdc, col);
    DrawTextW(hdc, txt, -1, &rc, flags);
    SelectObject(hdc, oldF);
}

static void paint_window(HWND hwnd) {
    PAINTSTRUCT ps;
    HDC hdc_win = BeginPaint(hwnd, &ps);

    RECT client;
    GetClientRect(hwnd, &client);
    int W = client.right - client.left;
    int H = client.bottom - client.top;

    HDC hdc = CreateCompatibleDC(hdc_win);
    HBITMAP hbm = CreateCompatibleBitmap(hdc_win, W, H);
    HGDIOBJ oldBm = SelectObject(hdc, hbm);
    SetBkMode(hdc, TRANSPARENT);

    /* Snapshot state */
    int tab, en, str_idx, sc_on, demo, prof_loaded;
    MellisugaStats st;
    wchar_t notice_copy[128];
    uint64_t notice_until;

    EnterCriticalSection(&g_lock);
    tab         = g_active_tab;
    en          = g_enabled;
    str_idx     = g_strength_idx;
    sc_on       = g_steady_click;
    demo        = g_demo_on;
    prof_loaded = g_profile_loaded;
    st          = g_cached_stats;
    copy_w(notice_copy, 128, g_notice_msg);
    notice_until = g_notice_until;
    LeaveCriticalSection(&g_lock);

    /* Warm Alabaster & Braun Industrial Palette */
    const COLORREF COL_BG        = RGB(244, 241, 234); /* Warm Alabaster */
    const COLORREF COL_SIDEBAR   = RGB(234, 229, 219); /* Warm Stone */
    const COLORREF COL_DIVIDER   = RGB(218, 211, 198); /* Stone Hairline */
    const COLORREF COL_CARD      = RGB(255, 255, 255); /* Pure Paper */
    const COLORREF COL_CARD_HOV  = RGB(250, 248, 244);
    const COLORREF COL_INK       = RGB(26,  25,  24);  /* Deep Carbon */
    const COLORREF COL_MUTED     = RGB(108, 103, 95);  /* Warm Graphite */
    const COLORREF COL_FAINT     = RGB(150, 144, 134);
    const COLORREF COL_PINE      = RGB(29,  111, 82);  /* Calm Forest Green (ON) */
    const COLORREF COL_PINE_SOFT = RGB(232, 245, 239);
    const COLORREF COL_ORANGE    = RGB(217, 78,  38);  /* Braun Signal Orange (Brand / Demo) */
    const COLORREF COL_ORG_SOFT  = RGB(253, 240, 234);

    g_hit_count = 0;

    /* Fill main background & left sidebar */
    const int side_w = sc(196);
    RECT r_side = { 0, 0, side_w, H };
    RECT r_main = { side_w, 0, W, H };
    fill_rect_solid(hdc, r_side, COL_SIDEBAR);
    fill_rect_solid(hdc, r_main, COL_BG);

    /* Crisp vertical hairline */
    RECT r_vdiv = { side_w - 1, 0, side_w, H };
    fill_rect_solid(hdc, r_vdiv, COL_DIVIDER);

    /* ==================== LEFT SIDEBAR ==================== */
    /* Brand mark: Braun vermilion tactile dot + OVERRIDE */
    draw_circle(hdc, sc(26), sc(32), sc(7), COL_ORANGE);
    RECT r_brand = { sc(42), sc(20), side_w - sc(12), sc(44) };
    draw_text_line(hdc, g_f_brand, COL_INK, r_brand, L"OVERRIDE", DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    RECT r_bsub = { sc(42), sc(42), side_w - sc(12), sc(58) };
    draw_text_line(hdc, g_f_cap, COL_MUTED, r_bsub, L"ACCESSIBILITY", DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    /* Sidebar Navigation Items */
    struct {
        int            tab_id;
        int            cmd_id;
        const wchar_t *title;
        const wchar_t *sub;
        int            live;
    } nav_items[3] = {
        { TAB_HAND,   CMD_TAB_HAND,   L"Mellisuga",     L"Mouse & Cursor", 1 },
        { TAB_SCREEN, CMD_TAB_SCREEN, L"Falco(n)",      L"Visual \u2022 Soon", 0 },
        { TAB_VOICE,  CMD_TAB_VOICE,  L"Napredak",      L"Voice \u2022 Soon",  0 },
    };

    int nav_y = sc(84);
    for (int i = 0; i < 3; ++i) {
        RECT rn = { sc(12), nav_y, side_w - sc(12), nav_y + sc(54) };
        int is_sel = (tab == nav_items[i].tab_id);
        int is_hov = (g_hover_cmd == nav_items[i].cmd_id);

        if (is_sel) {
            draw_round_rect(hdc, rn, sc(10), COL_CARD, COL_DIVIDER, 1);
            /* Tactile left accent bar */
            RECT bar = { rn.left + sc(4), rn.top + sc(12), rn.left + sc(8), rn.bottom - sc(12) };
            draw_round_rect(hdc, bar, sc(4), (i == 0 && en) ? COL_PINE : COL_ORANGE,
                            (i == 0 && en) ? COL_PINE : COL_ORANGE, 0);
        } else if (is_hov) {
            draw_round_rect(hdc, rn, sc(10), RGB(225, 219, 208), RGB(225, 219, 208), 0);
        }

        RECT rt1 = { rn.left + sc(16), rn.top + sc(9), rn.right - sc(24), rn.top + sc(29) };
        RECT rt2 = { rn.left + sc(16), rn.top + sc(29), rn.right - sc(12), rn.bottom - sc(7) };
        draw_text_line(hdc, g_f_btn, nav_items[i].live ? COL_INK : COL_MUTED,
                       rt1, nav_items[i].title, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        draw_text_line(hdc, g_f_small, nav_items[i].live ? COL_MUTED : COL_FAINT,
                       rt2, nav_items[i].sub, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        /* Live dot on Mellisuga */
        if (i == 0) {
            COLORREF dot_c = demo ? COL_ORANGE : (en ? COL_PINE : RGB(182, 176, 166));
            draw_circle(hdc, rn.right - sc(16), rn.top + sc(20), sc(4), dot_c);
        }

        add_hit(nav_items[i].cmd_id, rn, 1);
        nav_y += sc(62);
    }

    /* Sidebar Footer Controls (Hide to Tray + Quit) */
    RECT r_hdiv = { sc(16), H - sc(106), side_w - sc(16), H - sc(105) };
    fill_rect_solid(hdc, r_hdiv, COL_DIVIDER);

    RECT r_hide = { sc(12), H - sc(94), side_w - sc(12), H - sc(56) };
    if (g_hover_cmd == CMD_HIDE_TRAY) {
        draw_round_rect(hdc, r_hide, sc(8), RGB(223, 217, 206), RGB(223, 217, 206), 0);
    }
    draw_text_line(hdc, g_f_body, COL_INK, r_hide, L"  Hide to Tray", DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    add_hit(CMD_HIDE_TRAY, r_hide, 1);

    RECT r_quit = { sc(12), H - sc(50), side_w - sc(12), H - sc(14) };
    if (g_hover_cmd == CMD_QUIT_APP) {
        draw_round_rect(hdc, r_quit, sc(8), COL_ORG_SOFT, COL_ORANGE, 1);
    }
    draw_text_line(hdc, g_f_btn, COL_ORANGE, r_quit, L"  Quit  (F10)", DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    add_hit(CMD_QUIT_APP, r_quit, 1);

    /* ==================== MAIN WORKSPACE ==================== */
    const int mx = side_w + sc(28);
    const int mw = W - side_w - sc(56);

    if (tab == TAB_HAND) {
        /* Page Header */
        RECT r_t = { mx, sc(22), mx + mw, sc(52) };
        draw_text_line(hdc, g_f_h1, COL_INK, r_t, L"Mellisuga", DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_s = { mx, sc(52), mx + mw, sc(74) };
        draw_text_line(hdc, g_f_body, COL_MUTED, r_s,
                       L"Calms hand tremor and stops accidental slips when clicking.",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        /* --- HERO POWER CARD (Giant Tactile Click Target!) --- */
        RECT r_hero = { mx, sc(90), mx + mw, sc(174) };
        COLORREF h_bg = en ? COL_PINE_SOFT : (g_hover_cmd == CMD_TOGGLE_STAB ? COL_CARD_HOV : COL_CARD);
        COLORREF h_bd = en ? COL_PINE : (g_hover_cmd == CMD_TOGGLE_STAB ? RGB(170, 163, 150) : COL_DIVIDER);
        draw_round_rect(hdc, r_hero, sc(14), h_bg, h_bd, en ? 2 : 1);

        RECT r_ht1 = { r_hero.left + sc(20), r_hero.top + sc(16), r_hero.right - sc(110), r_hero.top + sc(44) };
        RECT r_ht2 = { r_hero.left + sc(20), r_hero.top + sc(46), r_hero.right - sc(110), r_hero.bottom - sc(14) };
        draw_text_line(hdc, g_f_h2, en ? COL_PINE : COL_INK, r_ht1,
                       en ? L"Mellisuga is ON" : L"Mellisuga is OFF",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        draw_text_line(hdc, g_f_body, COL_MUTED, r_ht2,
                       en ? L"Calming tremor in real time. Press F9 anytime to pause."
                          : L"Click here or press F9 to turn on smooth cursor control.",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        draw_tactile_switch(hdc, r_hero.right - sc(88), r_hero.top + sc(23), sc(68), sc(38), en, COL_PINE);
        add_hit(CMD_TOGGLE_STAB, r_hero, 1);

        /* --- STRENGTH SEGMENTED CONTROL --- */
        RECT r_slbl = { mx + sc(2), sc(192), mx + mw, sc(210) };
        draw_text_line(hdc, g_f_cap, COL_MUTED, r_slbl, L"STABILIZATION STRENGTH",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_strack = { mx, sc(214), mx + mw, sc(262) };
        draw_round_rect(hdc, r_strack, sc(12), COL_CARD, COL_DIVIDER, 1);

        const wchar_t *str_labels[3] = { L"Gentle", L"Balanced", L"Strong" };
        const int str_cmds[3]        = { CMD_STRENGTH_GENTLE, CMD_STRENGTH_BAL, CMD_STRENGTH_STRONG };
        int seg_pad = sc(4);
        int seg_w   = (mw - 2 * seg_pad) / 3;

        for (int s = 0; s < 3; ++s) {
            RECT rs = {
                r_strack.left + seg_pad + s * seg_w,
                r_strack.top + seg_pad,
                (s == 2) ? (r_strack.right - seg_pad) : (r_strack.left + seg_pad + (s + 1) * seg_w),
                r_strack.bottom - seg_pad
            };
            int active = (str_idx == s);
            int hov    = (g_hover_cmd == str_cmds[s]);
            if (active) {
                draw_round_rect(hdc, rs, sc(8), COL_INK, COL_INK, 0);
            } else if (hov) {
                draw_round_rect(hdc, rs, sc(8), COL_BG, COL_BG, 0);
            }
            draw_text_line(hdc, g_f_btn, active ? RGB(255, 255, 255) : COL_INK,
                           rs, str_labels[s], DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            add_hit(str_cmds[s], rs, 1);
        }

        /* --- STEADY CLICK CARD --- */
        RECT r_clk = { mx, sc(278), mx + mw, sc(344) };
        draw_round_rect(hdc, r_clk, sc(12),
                        (g_hover_cmd == CMD_TOGGLE_CLICK) ? COL_CARD_HOV : COL_CARD,
                        COL_DIVIDER, 1);

        RECT r_ct1 = { r_clk.left + sc(18), r_clk.top + sc(11), r_clk.right - sc(90), r_clk.top + sc(33) };
        RECT r_ct2 = { r_clk.left + sc(18), r_clk.top + sc(35), r_clk.right - sc(90), r_clk.bottom - sc(9) };
        draw_text_line(hdc, g_f_btn, COL_INK, r_ct1, L"Steady Click", DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        wchar_t click_sub[128];
        if (!sc_on) {
            copy_w(click_sub, 128, L"Off - click movements are not adjusted.");
        } else if (st.clicks_learned >= 2) {
            copy_w(click_sub, 128, L"Active - learned your hand motion and guarding clicks.");
        } else {
            fmt_w(click_sub, 128, L"Learning (%u/2 clicks) - stops cursor jump when clicking.", st.clicks_learned);
        }
        draw_text_line(hdc, g_f_small, (sc_on && st.clicks_learned >= 2) ? COL_PINE : COL_MUTED,
                       r_ct2, click_sub, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        draw_tactile_switch(hdc, r_clk.right - sc(68), r_clk.top + sc(18), sc(52), sc(30), sc_on, COL_PINE);
        add_hit(CMD_TOGGLE_CLICK, r_clk, 1);

        /* --- BOTTOM UTILITY ROW (3 Clean Action Pills) --- */
        int uy  = sc(360);
        int uh  = sc(42);
        int ug  = sc(8);
        int uw1 = sc(146);
        int uw2 = sc(110);
        int uw3 = mw - uw1 - uw2 - 2 * ug;

        /* 1. Save My Profile */
        RECT r_save = { mx, uy, mx + uw1, uy + uh };
        draw_round_rect(hdc, r_save, sc(10),
                        (g_hover_cmd == CMD_SAVE_PROFILE) ? COL_CARD_HOV : COL_CARD,
                        COL_DIVIDER, 1);
        draw_text_line(hdc, g_f_btn, COL_INK, r_save,
                       prof_loaded ? L"Update Profile" : L"Save Profile",
                       DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        add_hit(CMD_SAVE_PROFILE, r_save, 1);

        /* 2. Reset Adaptation */
        RECT r_rst = { mx + uw1 + ug, uy, mx + uw1 + ug + uw2, uy + uh };
        draw_round_rect(hdc, r_rst, sc(10),
                        (g_hover_cmd == CMD_RESET_LEARN) ? COL_CARD_HOV : COL_CARD,
                        COL_DIVIDER, 1);
        draw_text_line(hdc, g_f_btn, COL_MUTED, r_rst, L"Reset",
                       DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        add_hit(CMD_RESET_LEARN, r_rst, 1);

        /* 3. Try Tremor Demo */
        RECT r_demo = { mx + uw1 + uw2 + 2 * ug, uy, mx + mw, uy + uh };
        draw_round_rect(hdc, r_demo, sc(10),
                        demo ? COL_ORANGE : ((g_hover_cmd == CMD_TOGGLE_DEMO) ? COL_ORG_SOFT : COL_CARD),
                        demo ? COL_ORANGE : COL_DIVIDER, 1);
        draw_text_line(hdc, g_f_btn, demo ? RGB(255, 255, 255) : COL_ORANGE, r_demo,
                       demo ? L"Stop Demo (F6)" : L"Try Tremor Demo",
                       DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        add_hit(CMD_TOGGLE_DEMO, r_demo, 1);

        /* --- FOOTER STATUS / FEEDBACK LINE --- */
        RECT r_foot = { mx + sc(2), sc(416), mx + mw, sc(446) };
        int has_notice = (notice_copy[0] != L'\0' && GetTickCount64() < notice_until);
        if (has_notice) {
            draw_text_line(hdc, g_f_small, demo ? COL_ORANGE : COL_PINE, r_foot, notice_copy,
                           DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        } else {
            const wchar_t *foot_txt = prof_loaded
                ? L"Saved profile loaded  \u2022  Shortcuts: F9 ON/OFF, F6 Demo, F10 Quit  \u2022  100% Offline"
                : L"Shortcuts: F9 Toggle ON/OFF  \u2022  F6 Tremor Demo  \u2022  F10 Quit  \u2022  100% Offline";
            draw_text_line(hdc, g_f_small, COL_FAINT, r_foot, foot_txt,
                           DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        }
    } else if (tab == TAB_SCREEN) {
        RECT r_t = { mx, sc(22), mx + mw, sc(52) };
        draw_text_line(hdc, g_f_h1, COL_INK, r_t, L"Falco(n)", DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_s = { mx, sc(52), mx + mw, sc(74) };
        draw_text_line(hdc, g_f_body, COL_MUTED, r_s,
                       L"Sub-frame visual flicker & migraine shield - arriving in v0.4.",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_box = { mx, sc(96), mx + mw, sc(286) };
        draw_round_rect(hdc, r_box, sc(14), COL_CARD, COL_DIVIDER, 1);

        RECT r_b1 = { r_box.left + sc(24), r_box.top + sc(24), r_box.right - sc(24), r_box.top + sc(50) };
        draw_text_line(hdc, g_f_h2, COL_INK, r_b1, L"Real-time visual comfort for sensitive eyes",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_b2 = { r_box.left + sc(24), r_box.top + sc(58), r_box.right - sc(24), r_box.bottom - sc(24) };
        draw_text_line(hdc, g_f_body, COL_MUTED, r_b2,
                       L"Monitors your screen frame-by-frame to soften sudden flashes, "
                       L"3-60 Hz strobe patterns, and personal migraine triggers - "
                       L"without dimming normal content or slowing down your PC.\n\n"
                       L"This module plugs straight into this app in the next update.",
                       DT_LEFT | DT_WORDBREAK);
    } else {
        RECT r_t = { mx, sc(22), mx + mw, sc(52) };
        draw_text_line(hdc, g_f_h1, COL_INK, r_t, L"Napredak", DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_s = { mx, sc(52), mx + mw, sc(74) };
        draw_text_line(hdc, g_f_body, COL_MUTED, r_s,
                       L"Real-time speech fluency aid (< 5 ms) - arriving in v0.5.",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_box = { mx, sc(96), mx + mw, sc(286) };
        draw_round_rect(hdc, r_box, sc(14), COL_CARD, COL_DIVIDER, 1);

        RECT r_b1 = { r_box.left + sc(24), r_box.top + sc(24), r_box.right - sc(24), r_box.top + sc(50) };
        draw_text_line(hdc, g_f_h2, COL_INK, r_b1, L"Gentle fluency support for stuttering",
                       DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        RECT r_b2 = { r_box.left + sc(24), r_box.top + sc(58), r_box.right - sc(24), r_box.bottom - sc(24) };
        draw_text_line(hdc, g_f_body, COL_MUTED, r_b2,
                       L"Stays completely silent while you speak fluently. The instant "
                       L"a speech block begins (< 5 ms), it plays a brief, gentle choral "
                       L"cue in your headphones to help you glide past the word.\n\n"
                       L"Runs 100% locally with zero audio ever leaving your computer.",
                       DT_LEFT | DT_WORDBREAK);
    }

    BitBlt(hdc_win, 0, 0, W, H, hdc, 0, 0, SRCCOPY);
    SelectObject(hdc, oldBm);
    DeleteObject(hbm);
    DeleteDC(hdc);
    EndPaint(hwnd, &ps);
}

static int hit_test(int x, int y) {
    POINT pt = { x, y };
    for (int i = 0; i < g_hit_count; ++i) {
        if (g_hits[i].enabled && PtInRect(&g_hits[i].rc, pt)) {
            return g_hits[i].cmd_id;
        }
    }
    return 0;
}

/* ============================================================================
 * Main Window Procedure
 * ============================================================================ */

static LRESULT CALLBACK MainWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_INPUT:
            handle_raw_input(lParam);
            return 0;

        case WM_PAINT:
            paint_window(hwnd);
            return 0;

        case WM_ERASEBKGND:
            return 1;

        case WM_MOUSEMOVE: {
            int mx = (int)(short)LOWORD(lParam);
            int my = (int)(short)HIWORD(lParam);
            if (!g_tracking_mouse) {
                TRACKMOUSEEVENT tme;
                memset(&tme, 0, sizeof(tme));
                tme.cbSize    = sizeof(tme);
                tme.dwFlags   = TME_LEAVE;
                tme.hwndTrack = hwnd;
                TrackMouseEvent(&tme);
                g_tracking_mouse = 1;
            }
            int h = hit_test(mx, my);
            if (h != g_hover_cmd) {
                g_hover_cmd = h;
                InvalidateRect(hwnd, NULL, FALSE);
            }
            SetCursor(LoadCursorW(NULL, h ? IDC_HAND : IDC_ARROW));
            return 0;
        }

        case WM_MOUSELEAVE:
            g_tracking_mouse = 0;
            if (g_hover_cmd != 0) {
                g_hover_cmd = 0;
                InvalidateRect(hwnd, NULL, FALSE);
            }
            return 0;

        case WM_LBUTTONUP: {
            int mx = (int)(short)LOWORD(lParam);
            int my = (int)(short)HIWORD(lParam);
            int cmd = hit_test(mx, my);
            if (cmd != 0) dispatch_command(cmd);
            return 0;
        }

        case WM_COMMAND:
            dispatch_command((int)LOWORD(wParam));
            return 0;

        case WM_HOTKEY:
            if (wParam == HK_TOGGLE_STAB) dispatch_command(CMD_TOGGLE_STAB);
            else if (wParam == HK_TOGGLE_DEMO) dispatch_command(CMD_TOGGLE_DEMO);
            else if (wParam == HK_QUIT_APP)    dispatch_command(CMD_QUIT_APP);
            return 0;

        case WM_TRAY_ICON:
            if (lParam == WM_LBUTTONUP || lParam == WM_LBUTTONDBLCLK) {
                show_main_window();
            } else if (lParam == WM_RBUTTONUP || lParam == WM_CONTEXTMENU) {
                show_tray_context_menu(hwnd);
            }
            return 0;

        case WM_SUITE_SHOW:
            show_main_window();
            return 0;

        case WM_TIMER:
            if (wParam == TIMER_UI_ID) {
                update_tray_icon(0, 0);
                if (IsWindowVisible(hwnd)) {
                    InvalidateRect(hwnd, NULL, FALSE);
                }
            }
            return 0;

        case WM_DISPLAYCHANGE:
            refresh_virtual_screen();
            return 0;

        case WM_CLOSE:
            hide_to_tray();
            return 0;

        case WM_ENDSESSION:
            InterlockedExchange(&g_running, 0);
            if (g_mouse_hook) { UnhookWindowsHookEx(g_mouse_hook); g_mouse_hook = NULL; }
            remove_tray_icon();
            return 0;

        case WM_DESTROY:
            KillTimer(hwnd, TIMER_UI_ID);
            remove_tray_icon();
            PostQuitMessage(0);
            return 0;

        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

/* ============================================================================
 * WinMain Entry Point (Zero Console Window!)
 * ============================================================================ */

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE hPrev, LPSTR lpCmdLine, int nShowCmd) {
    (void)hPrev; (void)lpCmdLine; (void)nShowCmd;
    g_hinst = hInst;

    enable_dpi_awareness();
    refresh_virtual_screen();

    /* Single-instance guard */
    HANDLE hMutex = CreateMutexW(NULL, TRUE, MUTEX_NAME);
    if (hMutex && GetLastError() == ERROR_ALREADY_EXISTS) {
        HWND prev = FindWindowW(WND_CLASS_NAME, NULL);
        if (prev) PostMessageW(prev, WM_SUITE_SHOW, 0, 0);
        CloseHandle(hMutex);
        return 0;
    }

    /* Load embedded Mellisuga weights from memory (zero external files needed) */
    g_eng = mellisuga_create_from_memory(MELLISUGA_WEIGHTS_BIN, MELLISUGA_WEIGHTS_SIZE);
    if (!g_eng) {
        MessageBoxW(NULL, L"Failed to initialize OVERRIDE engine.",
                    L"OVERRIDE", MB_ICONERROR | MB_OK);
        if (hMutex) CloseHandle(hMutex);
        return 1;
    }

    build_profile_path(g_profile_path, sizeof(g_profile_path));
    if (mellisuga_load_profile(g_eng, g_profile_path) == 0) {
        g_profile_loaded = 1;
    }

    InitializeCriticalSection(&g_lock);
    mellisuga_get_stats(g_eng, &g_cached_stats);
    g_mouse_sens = query_windows_mouse_multiplier();

    POINT pt;
    GetCursorPos(&pt);
    g_phys_x = (float)pt.x;
    g_phys_y = (float)pt.y;
    g_last_sent_x = pt.x;
    g_last_sent_y = pt.y;

    HDC hdc_scr = GetDC(NULL);
    if (hdc_scr) {
        g_dpi = GetDeviceCaps(hdc_scr, LOGPIXELSX);
        if (g_dpi < 72) g_dpi = 96;
        ReleaseDC(NULL, hdc_scr);
    }

    /* Clean humanist sans-serif typography */
    g_f_brand = CreateFontW(-sc(15), 0, 0, 0, FW_BOLD,     0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_f_h1    = CreateFontW(-sc(24), 0, 0, 0, FW_BOLD,     0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_f_h2    = CreateFontW(-sc(17), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_f_body  = CreateFontW(-sc(13), 0, 0, 0, FW_NORMAL,   0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_f_btn   = CreateFontW(-sc(13), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_f_cap   = CreateFontW(-sc(10), 0, 0, 0, FW_BOLD,     0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    g_f_small = CreateFontW(-sc(12), 0, 0, 0, FW_NORMAL,   0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");

    g_ico_on   = create_badge_icon(29,  111, 82);  /* Calm Pine Green */
    g_ico_demo = create_badge_icon(217, 78,  38);  /* Braun Signal Orange */
    g_ico_off  = create_badge_icon(142, 136, 126); /* Warm Neutral Stone */

    WNDCLASSEXW wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize        = sizeof(WNDCLASSEXW);
    wc.lpfnWndProc   = MainWndProc;
    wc.hInstance     = hInst;
    wc.hIcon         = g_ico_on;
    wc.hIconSm       = g_ico_on;
    wc.hCursor       = LoadCursorW(NULL, IDC_ARROW);
    wc.lpszClassName = WND_CLASS_NAME;
    if (!RegisterClassExW(&wc)) {
        mellisuga_destroy(g_eng);
        DeleteCriticalSection(&g_lock);
        if (hMutex) CloseHandle(hMutex);
        return 1;
    }

    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT wr = { 0, 0, sc(684), sc(464) };
    AdjustWindowRectEx(&wr, style, FALSE, 0);
    int win_w = wr.right - wr.left;
    int win_h = wr.bottom - wr.top;
    int scr_w = GetSystemMetrics(SM_CXSCREEN);
    int scr_h = GetSystemMetrics(SM_CYSCREEN);

    g_hwnd = CreateWindowExW(
        0, WND_CLASS_NAME,
        L"OVERRIDE",
        style, (scr_w - win_w) / 2, (scr_h - win_h) / 2, win_w, win_h,
        NULL, NULL, hInst, NULL
    );
    if (!g_hwnd) {
        mellisuga_destroy(g_eng);
        DeleteCriticalSection(&g_lock);
        if (hMutex) CloseHandle(hMutex);
        return 1;
    }

    /* Register passive Raw Input mouse listener (background-safe, zero blocking) */
    RAWINPUTDEVICE rid;
    rid.usUsagePage = HID_USAGE_PAGE_GENERIC;
    rid.usUsage     = HID_USAGE_GENERIC_MOUSE;
    rid.dwFlags     = RIDEV_INPUTSINK;
    rid.hwndTarget  = g_hwnd;
    RegisterRawInputDevices(&rid, 1, sizeof(rid));

    /* Tray icon & global shortcuts (note: WH_MOUSE_LL is NOT installed until user turns ON!) */
    update_tray_icon(1, 0);
    RegisterHotKey(g_hwnd, HK_TOGGLE_STAB, 0, VK_F9);
    RegisterHotKey(g_hwnd, HK_TOGGLE_DEMO, 0, VK_F6);
    RegisterHotKey(g_hwnd, HK_QUIT_APP,    0, VK_F10);

    g_worker_thread = CreateThread(NULL, 0, worker_thread_proc, NULL, 0, NULL);
    SetTimer(g_hwnd, TIMER_UI_ID, 300, NULL);

    ShowWindow(g_hwnd, SW_SHOW);
    UpdateWindow(g_hwnd);

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    /* Clean shutdown */
    InterlockedExchange(&g_running, 0);
    if (g_mouse_hook) {
        UnhookWindowsHookEx(g_mouse_hook);
        g_mouse_hook = NULL;
    }
    if (g_worker_thread) {
        WaitForSingleObject(g_worker_thread, 2000);
        CloseHandle(g_worker_thread);
    }

    UnregisterHotKey(g_hwnd, HK_TOGGLE_STAB);
    UnregisterHotKey(g_hwnd, HK_TOGGLE_DEMO);
    UnregisterHotKey(g_hwnd, HK_QUIT_APP);

    if (g_ico_on)   DestroyIcon(g_ico_on);
    if (g_ico_demo) DestroyIcon(g_ico_demo);
    if (g_ico_off)  DestroyIcon(g_ico_off);
    if (g_f_brand)  DeleteObject(g_f_brand);
    if (g_f_h1)     DeleteObject(g_f_h1);
    if (g_f_h2)     DeleteObject(g_f_h2);
    if (g_f_body)   DeleteObject(g_f_body);
    if (g_f_btn)    DeleteObject(g_f_btn);
    if (g_f_cap)    DeleteObject(g_f_cap);
    if (g_f_small)  DeleteObject(g_f_small);

    DeleteCriticalSection(&g_lock);
    mellisuga_destroy(g_eng);
    if (hMutex) CloseHandle(hMutex);
    return 0;
}
