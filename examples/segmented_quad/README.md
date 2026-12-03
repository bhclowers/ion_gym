# segmented_quad: a deck from bare STL files

These 38 meshes are the starting point of the STL walkthrough,
`docs/ion_gym_stl_walkthrough.pdf`: a device given only as one STL file per
electrode, with no deck. The walkthrough drops them on I/O › Meshes in the
web client, makes the deck, sets its drives, solves the field and flies
ions through it.

## The meshes

| Files | Electrodes | Extent (mm) |
|---|---|---|
| `001_RF_A.stl` | RF electrode A | 10.9 in x, 3.2 in y, 150.7 in z |
| `002_RF_B.stl` | RF electrode B | 3.2 in x, 10.9 in y, 150.7 in z |
| `003_E1.stl` to `038_E36.stl` | 36 DC segments | 10.9 in x and y, 3.7 in z each |

All 38 share one frame, as exported from the assembly: the device's axis
is the z axis (x = y = 0), and the meshes run from z = 0 to z = 150.7 mm.
The DC segments follow one another along z every 4.2 mm, with 0.5 mm
between them. Lengths are in millimeters.

Making the deck moves the meshes into the deck's frame, where the box
around them, with its margin, starts at 0, 0, 0. At the walkthrough's
2 mm margin they move by 7.45 mm in x and y and 2 mm in z: the axis
lies at about x = y = 7.5 mm, where the walkthrough starts its ions, and
the meshes run from z = 2 mm.

## Why the names look like this

Each electrode takes its file's name without the extension, and the
electrodes are numbered in the order of the sorted names. The leading
number (`001` to `038`) keeps that order the electrodes' order, the RF
electrodes first. Every segment's name holds `_E` and its number, so a DC
ladder picks all 36 by the name pattern `*_E*` and runs them in number
order, `003_E1` first and `038_E36` last.

## Using them

1. Open I/O › Meshes and drop all 38 files (or Choose files…).
2. Type a pitch (the walkthrough uses 0.5 mm) and a deck name, and press
   Make the deck.
3. Follow the walkthrough for the drives, the source, the gas, the
   detector and the flight.
