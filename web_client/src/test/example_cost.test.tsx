// I/O › Examples: an example's solve size and cost before it is loaded
// (board R6_Files: the "?" gains the cost from deck.check). The deck is
// only read; the answers are the recorded fixtures.

import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import type { Fixture } from "../protocol/mockTransport";
import type { DeckCheck } from "../state/files";
import { requestsTo, setup, workspaceTab } from "./helpers";

const SIZED_REL = "quadrupole_analytic_rods_2d.json";
const recorded = recordedFixtures["deck_check_example"] as Fixture;
const sizedPath = (recorded.request.body?.args as { path: string }).path;
const sizedCheck = (recorded.response as { result: DeckCheck }).result;
const examples = (recordedFixtures["deck_examples"]?.response as { result: { decks: { rel: string; path: string; name: string }[] } }).result.decks;
const einzel = examples.find((d) => d.rel === "einzel_round_r-z.json") as { path: string; name: string };

async function openExamples(user: Awaited<ReturnType<typeof setup>>["user"]) {
  await user.click(workspaceTab("I/O"));
  return screen.findByRole("listbox", { name: "Example decks" });
}

function row(list: HTMLElement, rel: string): HTMLElement {
  return list.querySelector(`[data-example="${rel}"]`) as HTMLElement;
}

// Opens a row's "?" (keyboard focus, as hover does) and returns its cost.
function openDetails(list: HTMLElement, rel: string): HTMLElement {
  const r = row(list, rel);
  const button = within(r).getByRole("button", { name: /^Details of / });
  act(() => button.focus());
  return r.querySelector("[data-cost]") as HTMLElement;
}

describe("an example's cost before loading", () => {
  it("the list asks nothing; the ? asks deck.check of that one file and shows the engine's size line", async () => {
    const { user, mock } = await setup();
    const list = await openExamples(user);
    expect(requestsTo(mock, "deck.check")).toEqual([]);
    const cost = openDetails(list, SIZED_REL);
    await waitFor(() => expect(cost.getAttribute("data-cost")).toBe("sized"));
    expect(cost.textContent).toBe(sizedCheck.size?.text);
    expect(requestsTo(mock, "deck.check")).toEqual([{ path: sizedPath }]);
    expect(requestsTo(mock, "deck.load")).toEqual([]);
  });

  it("selecting an example asks its cost, so its ? has it", async () => {
    const { user, mock } = await setup();
    const list = await openExamples(user);
    await user.click(row(list, SIZED_REL));
    await waitFor(() => expect(requestsTo(mock, "deck.check")).toEqual([{ path: sizedPath }]));
    await waitFor(() => expect(row(list, SIZED_REL).querySelector("[data-cost]")?.getAttribute("data-cost")).toBe("sized"));
  });

  it("a check that fails shows the engine's message where the cost would be", async () => {
    // No answer is recorded for the einzel lens's check: the mock fails it
    // with its message, as the server would with its own.
    const { user } = await setup();
    const list = await openExamples(user);
    const cost = openDetails(list, "einzel_round_r-z.json");
    await waitFor(() => expect(cost.getAttribute("data-cost")).toBe("refused"));
    expect(cost.classList.contains("field-error")).toBe(true);
    expect(cost.textContent).toBe(`no recorded fixture for POST /api/command deck.check ${JSON.stringify({ path: einzel.path })}; the mock replays only recorded requests`);
  });

  it("a deck that is not sized shows why and the engine's reason", async () => {
    // The recorded check of a text that does not parse, answered for the
    // example's path.
    const parse = recordedFixtures["deck_check_parse"]?.response as { result: DeckCheck };
    const extra: Fixture = { request: recorded.request, response: parse };
    const { user } = await setup({ extra: [extra] });
    const list = await openExamples(user);
    const cost = openDetails(list, SIZED_REL);
    await waitFor(() => expect(cost.getAttribute("data-cost")).toBe("not-sized"));
    expect(cost.classList.contains("field-error")).toBe(true);
    const parseText = parse.result.problems.find((p) => p.kind === "parse")?.text;
    expect(Array.from(cost.children).map((c) => c.textContent)).toEqual([parse.result.size_why, parseText]);
  });

  it("while the check is read, the ? says so", async () => {
    const mock = createMockTransport();
    const answer = mock.command.bind(mock);
    // deck.check is asked and never answered
    mock.command = (name, args) => {
      if (name !== "deck.check") return answer(name, args);
      mock.requests.push({ method: "POST", path: "/api/command", body: { name, args } });
      return new Promise(() => undefined);
    };
    const { user } = await setup({ mock });
    const list = await openExamples(user);
    const cost = openDetails(list, SIZED_REL);
    await waitFor(() => expect(requestsTo(mock, "deck.check")).toEqual([{ path: sizedPath }]));
    expect(cost.getAttribute("data-cost")).toBe("checking");
    expect(cost.textContent).toBe("deck.check: checking…");
  });
});
