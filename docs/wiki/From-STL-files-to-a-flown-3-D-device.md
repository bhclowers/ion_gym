<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# From STL files to a flown 3-D device

This page is the STL walkthrough's slides as one page. It takes a device given only as STL files, one per electrode, to a flown 3-D deck in the web client: the meshes uploaded and made into a deck, its RF groups and DC ladder, the solve, the ion source, the gas, a detector, the flight and where the ions ended.

- [The walkthrough as a PDF](https://github.com/bhclowers/ion_gym/blob/main/docs/ion_gym_stl_walkthrough.pdf): the same slides.
- [The 38 STL files as a zip](https://github.com/bhclowers/ion_gym/raw/main/docs/ion_gym_stl_walkthrough_meshes.zip): unzip it and drop the files on I/O › Meshes to follow along. They also ship with ion_gym in `examples/segmented_quad`.

## What you need

- **One STL file per electrode**, exported from your CAD assembly so every file keeps the assembly's frame: each part lands where it sits in the instrument. Lengths are read as millimeters, and the views take z as the axial coordinate, so export the instrument with its axis along z.
- **Names that sort in electrode order.** Each electrode takes its file's name without the extension, and the electrodes are numbered in name order: a number in front, as in `001_RF_A`, `002_RF_B`, `003_E1` … `038_E36`, keeps them in the order you mean.
- **A shared pattern for electrodes that work together.** Every DC segment here has `_E` and its number in its name, so a DC ladder can pick them all by name (`*_E*`) and run them in number order.
- **To follow along:** the 38 files of this walkthrough, two RF electrodes and 36 DC segments, come as one zip beside the walkthrough's PDF, `docs/ion_gym_stl_walkthrough_meshes.zip`: unzip it and drop the files. They also ship with ion_gym in `examples/segmented_quad` (in an installed ion_gym, the `examples` folder inside the package).

## Upload the meshes

![walk_meshes_upload](images/walk_meshes_upload.png)

*I/O › Meshes with the 38 files of examples/segmented_quad dropped: one row per file in name order, and the View's preview of the meshes as their files give them.*

- Open **I/O › Meshes** and drop the 38 files on the drop area, or press **Choose files…** and pick them.
- The table lists each file as it was read: the electrode it becomes, its faces and its extent. A file that is not an STL is struck through, with the reason.
- The View draws the meshes as their files give them, one color per mesh. Nothing is loaded yet.

## Set up the deck

![walk_meshes_settings](images/walk_meshes_settings.png)

*The deck's settings: a pitch of 0.5 mm and the name typed, the margin and Solve as left at 2 mm and Full 3-D; under them, what the solve costs at that pitch.*

- **Pitch** 0.5 mm: the spacing of the solver's grid. It has no default. In 3-D, halving it gives eight times the nodes.
- **Deck name** `segmented_quad_example`.
- **Margin** 2 mm (its default): the vacuum around the meshes on every side.
- **Solve as** Full 3-D (its default): the meshes are solved as they are. 2-D (x–y plane) solves one section across z instead.
- Under the settings, the cost at this pitch: a 15 × 15 × 155 mm domain, 298,871 nodes, the memory and the estimated solve time. Then press **Make the deck**.

## The deck is made

![walk_deck_made](images/walk_deck_made.png)

*After Make the deck: Drives › Electrodes with the engine's summary, one electrode per mesh at 0 V, named after its file.*

- **Make the deck** builds the deck and loads it in one step (**Undo** takes it back), then opens **Drives › Electrodes**.
- There is one electrode per mesh, named after its file, in name order, each at 0 V. Nothing is solved yet.
- The ion source is not set: meshes say nothing about where ions start. **Fly** waits until it is set in **Ions › Source**.

## Check the geometry

![walk_view_geometry](images/walk_view_geometry.png)

*The View on the new deck: the sections and the 3-D view of the meshes as declared, before anything is solved.*

- The **View** tab shows the sections and the 3-D view; drag in the 3-D view to turn it.
- Check that each electrode sits where it should and that the axis runs along z. Overlapping metal is refused when the deck is made, naming the meshes.
- **Metal › Draw**: As designed draws the meshes as declared; As solved draws what the solver's grid sees (before a solve, the raster at the pitch).
- With the focus in a view: **F** fits it, **M** maximizes it, **V** steps to the next view.

## RF groups

![walk_rf_groups](images/walk_rf_groups.png)

*Drives › RF groups: RFA and RFB, sin at 150 V and 2 MHz, RFB at a phase of 180°.*

- In **Drives › RF groups**, press **Add group**. Type the name `RFA`, choose **Waveform** sin, type **Frequency** 2000000 Hz and **Amplitude (0-to-peak)** 150 V, and press **Add group**.
- Add `RFB` the same way.
- In the table, set RFB's **Phase** to 180 deg and press **Apply**: RFB runs half a cycle behind RFA, so the two RF electrodes always carry opposite voltages.

## A DC ladder across the segments

![walk_dc_ladder](images/walk_dc_ladder.png)

*Drives › DC ladders: the ladder DCL over the 36 segments, 20 V on the first and 5 V on the last.*

- In **Drives › DC ladders**, press **New DC ladder…** and type the **Ladder name** `DCL`.
- In **Add by name**, type `*_E*` and press **Add matching**: the 36 segments join. **Order**, by the number in the name, runs them from `003_E1` to `038_E36`.
- Type the **First electrode voltage** 20 V and the **Last electrode voltage** 5 V. The preview lists each member's DC, stepped evenly. Press **Build**.
- The ladder's card then lists its members in ladder order, in a box that scrolls.

## Assign the RF electrodes

![walk_electrodes](images/walk_electrodes.png)

*Drives › Electrodes after the RF electrodes are assigned: each electrode's DC, RF group and ladder.*

- In **Drives › Electrodes**, in the row of `001_RF_A`, add RFA under **RF groups**; in the row of `002_RF_B`, add RFB. Press **Apply**.
- The table now shows every electrode's drives: each RF electrode in its group, and the 36 segments in the ladder DCL with their stepped DC voltages.
- Each RF group's **Members**, in Drives › RF groups, sets the same.

## Solve the field

![walk_solve](images/walk_solve.png)

*After Solve: the field is solved once for this geometry and kept in the field cache.*

- Press **Solve** in the top bar. The engine solves one field per electrode (38 here) on the grid the pitch set; the solve takes about the **Est. solve** that I/O › Meshes showed.
- The field is solved once for this geometry and kept in the field cache. The voltages, the RF groups and the ladder weight the solved fields, so changing them needs no new solve, and the deck opened again later reads its field from the cache.
- **Fly** solves first when the field is not solved. The **Field cache…** button in **Solve › Grid** lists the fields kept.

## The ion source

![walk_source](images/walk_source.png)

*Ions › Source, Simple: the start position, an energy of 0 eV (the ions are born at rest) and the disc's radius; the disc's axis and the direction are set in Advanced.*

- In **Ions › Source**, Simple, set the **Start position** to x 7.5, y 7.5, z 10 mm: on the device's axis, near its entrance.
- **Energy** 0 eV and **Radius** 0.75 mm. Press **Apply**.
- Open **Advanced**, set the **Axis** to z (the disc then lies across the beam, in x–y at z = 10 mm) and the **Direction** to 0, 0, 0, and press **Apply** again.
- The ions are born at rest, on purpose: with no energy there is no beam to point, so the direction is zero and nothing warns. The DC ladder's field moves them toward the detector. The mass (556 Da) and the 100 ions are the new deck's own.

## Gas

![walk_gas](images/walk_gas.png)

*Physics › Gas: nitrogen on, at 0.001 Torr.*

- In **Physics › Gas**, turn **Gas on** and set the **Pressure** to 0.001 Torr. The gas is N₂ at 273 K and the collision model hard-sphere, the new deck's own.
- With gas on, each ion collides with the gas as it flies. The collisions are drawn at random, so two flights differ in their details.

## Run length

![walk_run_length](images/walk_run_length.png)

*Physics › Integration: the longest flight set to 800 µs.*

- In **Physics › Integration**, set the **Longest flight** to 800 µs (the new deck starts at 400 µs). An ion still flying then ends with the fate time out.
- The **Time step** stays at 1 ns. The readout under the form lists the clocks that bound it, here the RF period and the time between collisions.

## The detector: an impact plane

![walk_detector](images/walk_detector.png)

*Fly › Stations: the impact plane detector at z = 148 mm, its window 0 to 13 mm in x and in y.*

- In **Fly › Stations**, press **Add station**: **Name** `detector`, **Kind** impact plane, **Axis** z, **Position** 148 mm, and a **Window** of 0 to 13 mm in x and in y. Press **Apply**.
- An impact plane stops every ion that crosses it inside its window: the ion ends there, with the fate station impact plane, and where and when it crossed is kept. An ion outside the window passes.
- An impact plane with no window stops ions across the whole plane.

## Fly

![walk_fly](images/walk_fly.png)

*After Fly: the paths of the 100 ions in the View, from the source to the detector.*

- Press **Fly** in the top bar. The ions fly as a job, its progress beside **Stop**.
- When it ends, the View draws the ions' paths over the electrodes, and the **Stats** tab fills itself.
- The first flight after an install takes longer: the integrator is compiled once and kept.

## Where the ions ended

![walk_stats](images/walk_stats.png)

*The Stats tab after the flight: how many ions ended where.*

- The **Stats** tab counts the ions by how their flight ended: on the detector (station impact plane), on an electrode, or still flying when the longest flight ran out (time out).
- Each row gives the plane, the number of ions, their centroid and their rms radius there.
- **Transmission** counts the ions that end on the detector: an impact plane that is the deck's only stop is where it counts success. Nearly every ion arrives there; one still flying when the flight time ran out ends as a time out.
- Each flight draws new ions, and the gas scatters them at random, so the counts vary a little from one flight to the next.

## The detector's hits

![walk_impact](images/walk_impact.png)

*Analyze › Impact at the detector: where the ions struck it in x and y, and their arrival times.*

- In **Analyze › Impact**, choose the **Surface** detector and the **Plane** xy, and press **Show impacts**.
- The Impact tab draws where each ion struck the detector, and under it the histogram of their arrival times (**Histogram of** t).
- **Table view** lists the hits, and **Export CSV** saves them.

## Save the deck

![walk_save](images/walk_save.png)

*File › Save deck… writes the deck and its meshes.*

- **File › Save deck…** (Ctrl S, or Cmd S on a Mac) writes the deck file and, beside it, its 38 meshes, so the folder holds the whole deck. **Save to this computer…** sends the same as one zip.
- To open it again: **File › Open…**, which goes to I/O › Files. On the computer that made it, the deck file alone also opens: its meshes are found by their content.

## Where to go next

- **Change one thing and fly again:** a voltage or an RF amplitude (no new solve), the pressure, the mass, the detector's window.
- **The user manual**, `docs/ion_gym_user_manual.pdf`:
  - chapters 4 and 5, Geometry and Solving the field: the pitch, symmetry and what a solve costs;
  - chapter 7, Flying ions: sources, gas, the time step and stations;
  - chapter 9, Reading results: every analysis;
  - chapter 11, When the toolkit refuses: reading the guards;
  - chapter 13, the web client, workspace by workspace.
- **Help in the client:** the **?** beside a setting explains it, and Ctrl K (Cmd K on a Mac) finds any command by name.
