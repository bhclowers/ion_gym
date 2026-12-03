<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# ion_gym

![The ion_gym web client: a SLIM device's x-y section with its potential and the ions' paths](images/hero_slim_2d.png)

ion_gym is a Python toolkit for ion optics simulation. Geometry, voltages, drive waveforms, gas conditions and the ion source are declared in a JSON specification file. The toolkit solves the fields and flies the ions with its own solver and trajectory kernel, from a script, a notebook, the browser-based web client or an AI client through the MCP server.

These pages are the user manual, one chapter per page, the STL walkthrough, and catalogs of the shipped example decks and notebooks. The same manual is available as a [PDF](https://github.com/bhclowers/ion_gym/blob/main/docs/ion_gym_user_manual.pdf).

## The workflow

A deck goes through the web client's workspaces from left to right. Each one has its section in the web-client reference.

```mermaid
flowchart LR
    load["I/O"]
    drives["Drives"]
    solve["Solve"]
    ions["Ions"]
    physics["Physics"]
    fly["Fly"]
    analyze["Analyze"]
    load --> drives --> solve --> ions --> physics --> fly --> analyze
    click load "https://github.com/bhclowers/ion_gym/wiki/Web-client-reference-workspace-by-workspace#io-key-1"
    click drives "https://github.com/bhclowers/ion_gym/wiki/Web-client-reference-workspace-by-workspace#drives-key-2"
    click solve "https://github.com/bhclowers/ion_gym/wiki/Web-client-reference-workspace-by-workspace#solve-key-3"
    click ions "https://github.com/bhclowers/ion_gym/wiki/Web-client-reference-workspace-by-workspace#ions-key-4"
    click physics "https://github.com/bhclowers/ion_gym/wiki/Web-client-reference-workspace-by-workspace#physics-key-5"
    click fly "https://github.com/bhclowers/ion_gym/wiki/Web-client-reference-workspace-by-workspace#fly-key-6"
    click analyze "https://github.com/bhclowers/ion_gym/wiki/Web-client-reference-workspace-by-workspace#analyze-key-7"
```

[I/O](Web-client-reference-workspace-by-workspace#io-key-1) → [Drives](Web-client-reference-workspace-by-workspace#drives-key-2) → [Solve](Web-client-reference-workspace-by-workspace#solve-key-3) → [Ions](Web-client-reference-workspace-by-workspace#ions-key-4) → [Physics](Web-client-reference-workspace-by-workspace#physics-key-5) → [Fly](Web-client-reference-workspace-by-workspace#fly-key-6) → [Analyze](Web-client-reference-workspace-by-workspace#analyze-key-7)

## Start here

| I want to | Read |
|---|---|
| Install ion_gym and fly a first deck | [2. Quick start](Quick-start) |
| See what the toolkit does and does not do | [1. What this toolkit is](What-this-toolkit-is) |
| Open a shipped instrument | [Examples](Examples) |
| Write or edit a deck file | [3. The specification file](The-specification-file) |
| Draw electrodes or import STL meshes | [4. Geometry](Geometry) |
| Build a deck from STL files | [From STL files to a flown 3-D device](From-STL-files-to-a-flown-3-D-device) |
| Know which solver and integrator a deck gets | [5. Solving the field](Solving-the-field) |
| Choose a gas model (HS or SDS) and a time step | [7. Flying ions](Flying-ions) |
| Read how each ion ended | [9. Reading results](Reading-results) |
| Chain stages into one instrument | [10. Multi-stage instruments (assemblies)](Multi-stage-instruments-assemblies) |
| Understand a refusal or a warning | [11. When the toolkit refuses: reading the guards](When-the-toolkit-refuses-reading-the-guards) |
| Find a control in the web client | [13. Web client reference (workspace by workspace)](Web-client-reference-workspace-by-workspace) |
| Check the physics against known answers | [Notebooks](Notebooks) |

## Walkthrough

- [[From STL files to a flown 3-D device|From-STL-files-to-a-flown-3-D-device]]: from a device given only as STL files to a flown 3-D deck in the web client, step by step, with the meshes to follow along

## Manual

- [[1. What this toolkit is|What-this-toolkit-is]]
- [[2. Quick start|Quick-start]]
- [[3. The specification file|The-specification-file]]
- [[4. Geometry|Geometry]]
- [[5. Solving the field|Solving-the-field]]
- [[6. From potential to field|From-potential-to-field]]
- [[7. Flying ions|Flying-ions]]
- [[8. The pseudopotential view|The-pseudopotential-view]]
- [[9. Reading results|Reading-results]]
- [[10. Multi-stage instruments (assemblies)|Multi-stage-instruments-assemblies]]
- [[11. When the toolkit refuses: reading the guards|When-the-toolkit-refuses-reading-the-guards]]
- [[12. Limitations|Limitations]]
- [[13. Web client reference (workspace by workspace)|Web-client-reference-workspace-by-workspace]]
- [[14. References|References]]
- [[Appendix A. The instrument specification, shape by shape|Appendix-A-The-instrument-specification-shape-by-shape]]

## Catalogs

- [[Examples]]: the 17 example decks I/O › Examples offers, each drawn
- [[Notebooks]]: the teaching and validation notebooks
