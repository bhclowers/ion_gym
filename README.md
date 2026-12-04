# ion_gym

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24805429.svg)](https://doi.org/10.5281/zenodo.24805429)

ion_gym simulates how ions move through electric fields: lenses, ion
guides, traps, ion funnels, drift tubes and time-of-flight analyzers.
You pick or build a device, ion_gym solves its electric field, and then
it flies ions through it and shows you where they go, all in your web
browser.

Developed in the Clowers Research Group, Washington State University,
as the design and validation environment for systems used to manipulate gas-phase ions.

<p align="center"><img src="docs/images/readme_orbitrap.png" width="520"
alt="An Orbitrap drawn by ion_gym in 3-D: the outer electrode cut away to
show ion paths winding around the central electrode"></p>

## What you can do with it

- Open one of 17 ready-made example devices and fly ions through it in
  a few clicks.
- Change voltages, RF drives, the ions and the gas, and see the result.
- Measure where ions land, how long they take and how many get through.
- Follow the notebooks in `notebooks/`, a course that builds from the
  physics up.

## Install (once)

You need a computer running Windows, macOS or Linux, about 1.5 GB of
free disk space for Miniconda and ion_gym, and an internet connection
for the install. Solved fields are kept in a cache so each device is
solved only once; with every example device solved, the cache takes
about 2 GB more. `docs/ADVANCED_SETUP.md` says where the cache lives,
how to move it, and that deleting it is always safe.

**1. Install Miniconda.** Miniconda gives you Python and a tool, `conda`,
that keeps ion_gym's software separate from everything else on your
computer. Download the installer for your system from
https://docs.anaconda.com/miniconda/ and run it with the default
choices.

**2. Get ion_gym.** On the ion_gym GitHub page,
https://github.com/bhclowers/ion_gym, click the green **Code** button
and choose **Download ZIP**. Unzip it, rename the folder to
`ion_gym` if it is called something like `ion_gym-main`, and move it
somewhere simple:

- Windows: `C:\ion_gym`
- macOS or Linux: your home folder, so it is `~/ion_gym`

Do not put it inside OneDrive, iCloud Drive, Dropbox or another synced
folder (on Windows, that often includes Desktop and Documents). Syncing
fights with the files ion_gym writes while it runs and makes the app
freeze or fail to save.

**3. Open a terminal.**

- Windows: open the Start menu and run **Anaconda Prompt (miniconda3)**.
- macOS: open **Terminal** (in Applications › Utilities).

**4. Make ion_gym's environment and install it.** Type these lines one at
a time, pressing Enter after each. The last one takes a few minutes.

    conda create -n ion_gym python=3.12 -y
    conda activate ion_gym
    cd ~/ion_gym
    python -m pip install -r requirements.txt

On Windows, the third line is `cd C:\ion_gym` instead.

## Start the app (every time)

Open the terminal as in step 3, then type:

    conda activate ion_gym
    cd ~/ion_gym
    ion-gym ui

(On Windows, `cd C:\ion_gym`.) Your web browser opens with ion_gym in
it. **Keep the terminal window open while you work**: closing it stops
the app.

To quit, click the **ig** badge at the top left of the app and choose
**Quit ion_gym…**, or press Ctrl+C in the terminal.

## Your first flight (about five minutes)

1. Press **I/O** in the row of workspaces along the top (or the 1
   key), open **Examples**, select **Einzel Lens (r-z)** and press
   **Load**. An einzel lens is three tubes that focus a beam of ions.
2. Press **Fly** at the top right. ion_gym solves the lens's electric
   field (a few seconds), then flies 12 ions through it. Their paths
   draw over the electrodes in the **View** tab. The very first flight
   after starting the app can take up to a minute while ion_gym prepares
   its calculations.
3. In the view's **Show** row, turn on **Contours** to see the
   equipotential lines the ions flew through.
4. Open the **Stats** tab on the right: all 12 ions reach the end of
   the lens, with a median time of flight near 19 µs.
5. Try a change: open **Drives**, and in the **Electrodes** table type a
   different DC voltage for one electrode, press **Apply**, then press
   **Fly** again. The field is not solved again for a voltage change, so
   the new flight is quick.

Most settings have a **?** beside them that explains what they do, and
Ctrl+K (Cmd+K on a Mac) finds any command by name.

## Learn more

- **The user manual**, `docs/ion_gym_user_manual.pdf`. Chapter 2 is a
  longer version of the first flight above.
- **The STL walkthrough**, `docs/ion_gym_stl_walkthrough.pdf`: slides
  that take a device given only as STL files, one per electrode, to a
  flown 3-D deck in the web client. To follow along, its 38 files come
  as one zip beside it, `docs/ion_gym_stl_walkthrough_meshes.zip`, and
  are also in `examples/segmented_quad`.
- **The wiki**, the same manual as web pages with pictures:
  `docs/wiki/Home.md`.
- **The notebooks** in `notebooks/`. With the environment active and in
  the `ion_gym` folder, `jupyter lab` opens them in your browser.
- **Everything else** (other install methods, the app's options, where
  files are saved, using ion_gym with an AI assistant or from scripts,
  and the tests): `docs/ADVANCED_SETUP.md`.

## If something goes wrong

- **`conda` is not recognized.** On Windows, use the Anaconda Prompt,
  not the plain Command Prompt. On macOS, close Terminal and open it
  again after installing Miniconda.
- **`ion-gym` is not recognized.** The environment is not active: run
  `conda activate ion_gym` first.
- **The page says it lost its connection.** The terminal running the
  app was closed. Start the app again. Work you did not save (File menu)
  is lost when the app stops, so save decks you want to keep.
- **The app freezes, or saving fails with a permission error.** The
  `ion_gym` folder is probably in a synced folder; move it (step 2).
- **A device refuses to load or fly.** The message names what is wrong
  and how to fix it.

## What ion_gym does not do

Ions fly independently (no space charge), there are no chemical
reactions between ions and gas, no magnetic fields, and the field
solver works on a regular grid. If your problem needs these,
`docs/RELATED_SOFTWARE.md` lists tools that cover them.

## Citing ion_gym

If you use ion_gym in published work, please cite it. Every release is
archived on Zenodo; the DOI
[10.5281/zenodo.24805429](https://doi.org/10.5281/zenodo.24805429)
always resolves to the latest release, and each release's Zenodo record
gives its own DOI for citing that exact version. `CITATION.cff` holds the
same metadata, and GitHub's "Cite this repository" button formats it.

## Copyright

Copyright (C) 2026 Brian Clowers / Washington State University.

## Acknowledgment

Support for this work was provided in part by NIGMS R35GM161833.

## License

GPL v3 — see `LICENSE`.

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the
Free Software Foundation, either version 3 of the License, or (at your
option) any later version. It is distributed WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for details.
