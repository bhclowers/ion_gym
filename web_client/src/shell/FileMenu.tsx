// The top bar's File menu (board R6_Files): the common file actions from
// any workspace. Open… (Ctrl O) goes to I/O › Files; Save deck… (Ctrl S)
// opens the save dialog; the other saves open the same dialog; Revert to the
// launch deck asks first. Each item is disabled with its reason. The list
// and its keys are the top bar's one menu component (Menu).

import { IconChevronDown, IconFile } from "@tabler/icons-react";
import { useState } from "react";
import { useAssemblyShow } from "../state/assembly";
import { useApp } from "../state/context";
import { downloadReason, useDeckChanges, useDownloadsRefused } from "../state/files";
import { Menu, type MenuEntry } from "./Menu";
import { askLocal, produceBytes, toComputerLabel, ToComputerLine, useToComputer } from "./panels/FilesObjects";
import { ICON_SIZE, ICON_STROKE } from "./ui";

export function FileMenu() {
  const state = useApp((s) => s.state);
  const setWorkspace = useApp((s) => s.setWorkspace);
  const setSection = useApp((s) => s.setSection);
  const openSave = useApp((s) => s.openSave);
  const requestRevert = useApp((s) => s.requestRevert);
  const send = useApp((s) => s.send);
  const transport = useApp((s) => s.transport);
  const { changes } = useDeckChanges();
  const { show } = useAssemblyShow();
  const refused = useDownloadsRefused();
  // one transfer at a time from the menu; its line sits beside the button
  const door = useToComputer();
  const [sent, setSent] = useState<string>("deck.save");
  // the deck or the instrument sent to this computer under the save
  // dialog's own name for it (deck.changes' save_default, the assembly's
  // file name)
  const sendSaved = (command: string, name: string) => {
    setSent(command);
    void door.start({
      transport,
      command,
      local: () => askLocal(send, { for_command: command, name }),
      produce: () => produceBytes(send, command, { filename: name }),
    });
  };
  const deckName = changes?.save_default.name ?? null;
  const assemblyName = show?.file_name ?? null;
  const hasDeck = (state?.deck ?? null) !== null;
  const noDeck = hasDeck ? null : "no deck is loaded";
  // assembly.save with no path returns the instrument's bytes (R6_Files:
  // Download instrument, disabled until an assembly is open)
  const noAssembly = (state?.assembly ?? null) !== null ? null : "no assembly is loaded: open one from I/O › Files";
  const noRun = (state?.runs ?? []).length > 0 ? null : "no run is stored: fly the ions first";
  const n = changes?.n_changes ?? null;

  const files = () => {
    setWorkspace("load");
    setSection("load", "files");
  };
  const items: MenuEntry[] = [
    { label: "Open…", key: "Ctrl O", note: "I/O › Files", disabled: null, go: files, command: "files.list" },
    { label: "Upload deck and meshes…", note: "a .json with its .stl files: I/O › Files › Upload…", disabled: null, go: files },
    "sep",
    { label: "Save deck…", key: "Ctrl S", note: n === null ? undefined : n === 0 ? "no changes since it was loaded or saved" : `${n} change${n === 1 ? "" : "s"} not saved`, disabled: noDeck, go: () => openSave({ what: "deck" }), command: "deck.save" },
    {
      label: toComputerLabel("deck"),
      note: refused ? "downloads are not served" : undefined,
      disabled: noDeck ?? downloadReason(refused) ?? (deckName === null ? "deck.changes has not answered yet" : door.busyWhy),
      go: () => deckName !== null && sendSaved("deck.save", deckName),
      command: "deck.save",
    },
    { label: "Save solved field…", disabled: noDeck, go: () => openSave({ what: "field" }), command: "field.save" },
    { label: "Save run…", note: "the active run as a .traj.npz", disabled: noRun, go: () => openSave({ what: "run", run: null }), command: "run.save" },
    { label: "Export run…", note: "CSV or NPZ", disabled: noRun, go: () => openSave({ what: "export", run: null }), command: "run.export" },
    {
      label: toComputerLabel("instrument"),
      note: noAssembly !== null ? "no assembly loaded" : refused ? "downloads are not served" : undefined,
      disabled: noAssembly ?? downloadReason(refused) ?? (assemblyName === null ? "assembly.show has not answered yet" : door.busyWhy),
      go: () => assemblyName !== null && sendSaved("assembly.save", assemblyName),
      command: "assembly.save",
    },
    "sep",
    {
      label: "Revert to the launch deck…",
      note: "drops the stored runs; asks first",
      disabled: state?.launch ? null : "this session started with no deck, so there is none to go back to",
      go: requestRevert,
      command: "session.revert_launch",
    },
  ];

  return (
    <Menu
      name="File"
      className="file-menu"
      buttonClass="btn file-menu-btn"
      title="File: open, save, download, export (Ctrl O, Ctrl S)"
      button={
        <>
          <IconFile size={ICON_SIZE} stroke={ICON_STROKE} aria-hidden="true" /> File <IconChevronDown size={14} stroke={ICON_STROKE} aria-hidden="true" />
        </>
      }
      items={items}
    >
      <ToComputerLine door={door} history={sent} />
    </Menu>
  );
}
