/*
 * Cooja Script editor: save PowerTracker radio statistics to a text file.
 *
 * Use (one Cooja run = one condition + one seed):
 *   1. Open the simulation, then Tools > PowerTracker (keep its window open).
 *   2. Tools > Simulation script editor: paste this file, edit OUT below,
 *      tick "Activate", then Start the simulation.
 *   3. Every 30 s (simulated time) OUT is rewritten with the cumulative
 *      statistics since PowerTracker was opened ("Sky_4 ON <us> us <pct> %").
 *   4. Read OUT with host_v1/experiments/parse_cooja_logs.py --powertracker OUT.
 *
 * OUT's folder must exist (mkdir -p first). OUT must not contain two slashes
 * in a row: Cooja's script parser treats them as the start of a comment.
 * Not tested on this Contiki tree: if Cooja reports a script error, copy the
 * PowerTracker numbers by hand into a text file in the same format.
 */
TIMEOUT(86400000);

var OUT = "/mnt/hgfs/send/send/results/cooja/powertracker_light_seed1.txt";
var NAMES = ["org.contikios.cooja.plugins.PowerTracker", "PowerTracker"];

function tracker() {
  var cooja = null;
  try { cooja = sim.getCooja(); } catch (e) { cooja = null; }
  if (cooja == null) { try { cooja = sim.getGUI(); } catch (e2) { return null; } }
  for (var i = 0; i < NAMES.length; i++) {
    try {
      var p = cooja.getStartedPlugin(NAMES[i]);
      if (p != null) { return p; }
    } catch (e3) { }
  }
  return null;
}

function dump() {
  var pt = tracker();
  if (pt == null) {
    log.log("PowerTracker is not open: Tools > PowerTracker\n");
    return;
  }
  var text = "" + pt.radioStatistics();
  var w = new java.io.FileWriter(OUT, false);
  w.write("# sim_ms=" + sim.getSimulationTimeMillis() + "\n" + text);
  w.close();
  log.log("PowerTracker saved at " + sim.getSimulationTimeMillis() + " ms to " + OUT + "\n");
}

GENERATE_MSG(30000, "powertracker-dump");
while (true) {
  YIELD();
  if (msg.equals("powertracker-dump")) {
    try { dump(); } catch (e) { log.log("PowerTracker dump failed: " + e + "\n"); }
    GENERATE_MSG(30000, "powertracker-dump");
  }
}
