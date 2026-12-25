# OVERRIDE-2

A free, lightweight, 100% offline Windows accessibility suite built on a **Zero-Backprop C11/AVX2** architecture (`~600 KB RAM`, `0% GPU`, `< 2 µs` per step, single standalone `.exe`).

> *OVERRIDE-2 is an open-source assistive technology project, not a certified medical device.*

## Modules

| Module | Domain | Status | What it does |
| :--- | :--- | :--- | :--- |
| **Mellisuga** | Mouse & Cursor (`500 Hz`) | **Live (`v0.3.1`)** | Calms hand tremor (`4–12 Hz`) with zero buffering lag and prevents accidental cursor slips when clicking (**Steady Click**). |
| **Falco(n)** | Visual Shield (`144 Hz`) | *Coming in `v0.4`* | Sub-frame shield against `3–60 Hz` flicker, strobe flashes, and personal migraine triggers. |
| **Napredak** | Speech Fluency (`< 5 ms`) | *Coming in `v0.5`* | Trigger-only fluency support for stuttering that stays silent during fluent speech. |

## Quick Start (Windows 10 / 11)

1. Download or clone this repository.
2. Double-click **`Start Override.bat`**.
   * On first run, it automatically compiles a standalone **`Override.exe`** (all neural weights are embedded inside the executable) and launches the app.
   * Requires a C compiler in `PATH` (`gcc` via [WinLibs MinGW-w64](https://winlibs.com/), `clang`, or Visual Studio `cl`).
3. After the first build, **`Override.exe`** is completely self-contained — you can copy it to your Desktop or attach it to **GitHub Releases** so end users only double-click one file.

## How to Use Mellisuga

* **Safe startup:** Mellisuga always starts **OFF** so your mouse is never surprised.
* **Toggle ON / OFF:** Click the main switch or press **`F9`** anywhere.
* **Strength:** Pick **Gentle**, **Balanced**, or **Strong**.
* **Steady Click:** Learns your click motion automatically after 2 clicks to stop cursor slips on buttons.
* **Save Profile:** Saves your adapted hand profile locally in `%APPDATA%\OVERRIDE-2\mellisuga_profile.bin` so it loads automatically next time.
* **Try Tremor Demo (`F6`):** Simulates hand tremor and click-jerk on a steady hand so anyone can test Mellisuga immediately.

### Global Shortcuts

| Key | Action |
| :--- | :--- |
| **`F9`** | Turn **Mellisuga** ON / OFF |
| **`F6`** | Turn **Tremor Demo** ON / OFF |
| **`F10`** | Quit OVERRIDE safely (releases all hooks) |

## Repository Structure

```text
OVERRIDE-2/
├── Start Override.bat        # 1-click build & launch for Windows
├── README.md                 # Documentation
├── LICENSE                   # MIT License
├── .gitignore
└── internal/
    ├── build.ps1             # Automated GCC / Clang / MSVC AVX2 build script
    ├── train_export.py       # Zero-Backprop HiPPO-FFT offline trainer & weight exporter
    ├── data/test_traces.bin  # 7-profile benchmark dataset
    └── src/
        ├── override_app.c    # Standalone Win32 GUI, Tray, Raw Input & WH_MOUSE_LL host
        ├── mellisuga_core.c  # 5-block OVERRIDE-2 C11/AVX2 real-time engine
        ├── mellisuga_core.h
        ├── mellisuga_weights.h
        └── mellisuga_bench.c # Native C11 latency & 7-profile accuracy benchmark
```

## License

Released under the [MIT License](LICENSE).
