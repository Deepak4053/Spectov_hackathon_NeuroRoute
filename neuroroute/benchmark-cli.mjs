import { benchmark } from "./dist/benchmark.mjs";
import { fixtures } from "./tests/fixtures.mjs";

const result = await benchmark({ attachments: await fixtures() });
if (process.argv.includes("--json")) {
  console.log(JSON.stringify(result, null, 2));
} else {
  const table = {};
  for (const mode of ["adaptive", "fixed"]) {
    const stats = result[mode];
    table[mode] = {
      "Cases passed": `${stats.passed}/${stats.total}`, "Mean CU": stats.units.toFixed(2),
      "p50 ms": stats.p50.toFixed(4), "p95 ms": stats.p95.toFixed(4), "API calls": stats.calls,
    };
  }
  console.table(table);
  console.log(`Mean compute savings: ${result.computeSaved.toFixed(1)}%`);
  for (const row of result.rows) {
    for (const mode of ["adaptive", "fixed"]) {
      if (!row[mode].passed) console.log(`Failed case [${mode}] ${row.name}: ${row[mode].answer}`);
    }
  }
}
