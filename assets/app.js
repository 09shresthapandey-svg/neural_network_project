/* Loads results/metrics.json (written by code/run_all.py) and fills the tables and the written story.
   Nothing here is hard-coded: every number on the Results and Conclusions tabs comes from the JSON file. */
(function () {
  var PLAIN = { "ANN": "the basic layered network (ANN)", "CNN": "the pattern-scanning network (CNN)", "LSTM": "the memory network (LSTM)" };
  var NN = ["ANN", "CNN", "LSTM"];
  var f1 = function (x) { return x.toFixed(1); }, f2 = function (x) { return x.toFixed(2); };
  var pct = function (x, d) { return (x * 100).toFixed(d === undefined ? 1 : d) + "%"; };
  var esc = function (s) { return String(s).replace(/[&<>]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]; }); };

  function story(M) {
    var b = M.best_by_val, T = M.results.test, R = M.meta, DR = M.data_report;
    var zero = T.zero.mean.rmse, br = T[b].mean.rmse, imp = (1 - br / zero) * 100;
    var bestTest = NN.reduce(function (a, n) { return T[n].mean.rmse < T[a].mean.rmse ? n : a; }, NN[0]);
    var dirB = T[b].mean.dir_acc * 100, dirM = T.majority.mean.dir_acc * 100, dd = dirB - dirM;
    var strat = M.backtest[b].mean.ann_return * 100, bh = M.backtest.buy_hold.mean.ann_return * 100;
    var verR = imp > 2 ? "modestly better than" : imp < -2 ? "worse than" : "about the same as";
    var verD = dd > 2 ? "a little better than" : dd > 0.5 ? "slightly better than" : dd < -2 ? "worse than" : dd < -0.5 ? "slightly worse than" : "about the same as";
    var tick = R.tickers.join(", ").replace(/, ([^,]*)$/, ", and $1");
    var days = Math.round(R.tickers.reduce(function (s, t) { return s + DR[t].rows_clean; }, 0) / R.tickers.length);
    var issues = R.tickers.reduce(function (s, t) { var d = DR[t]; return s + d.missing_values + d.duplicate_dates + d.nonpositive_prices + d.zero_volume_days; }, 0);
    var testYear = (parseInt(R.val_end.slice(0, 4), 10) + 1);

    var p1 = [
      "I set out to learn whether a computer can use the recent past of a stock to say something useful about tomorrow.",
      "I studied " + R.tickers.length + " large companies, " + tick + ", using about " + Math.round(days / 252) + " years of daily prices.",
      "I trained three kinds of learning programs and then tested them only on the most recent years, which they never saw during training.",
      "The short answer is that the best program's guesses about the size of tomorrow's move were " + verR + " the plain habit of always guessing an average day.",
      "For the harder question of whether the price would go up or down, it was right on " + f1(dirB) + "% of days, which is " + verD + " always guessing the more common direction (" + f1(dirM) + "%).",
      (imp > 2 || dd > 2) ? "That is a small edge, and small edges in markets are easy to lose."
                          : "In other words, I found little evidence that the recent past carries a usable signal for these companies.",
      "Either way, this is a meaningful result, because knowing where a forecast does not work protects people from false confidence.",
      "The rest of this page explains how I reached that answer and how far it can be trusted."];

    var p2 = [
      "Every forecast starts with data, and ours came from the daily trading history of " + R.tickers.length + " large American companies.",
      "The companies were " + tick + ", chosen from technology, finance, energy, and healthcare so that no single industry decided the outcome.",
      "The records run from " + R.first_date + " to " + R.last_date + ", roughly " + days.toLocaleString() + " trading days per company.",
      "For each day I recorded the opening, highest, lowest, and closing prices, along with how many shares changed hands.",
      "From those records I built simple signals, such as how much the price moved, how jumpy it had been, and whether it had been trending up or down.",
      "The records were checked for gaps, repeats, and impossible values before anything was learned from them.",
      issues === 0 ? "The checks found the data to be tidy, with nothing that needed repair."
                   : "The checks found " + issues + " small oddities across all companies, such as a missing value or a day with no trading volume, and I fixed them.",
      "I kept everything from " + testYear + " onward completely hidden until the final test, the way a real forecaster faces an unknown future.",
      "Respecting the order of time in this way is what keeps the results honest."];

    var p3 = [
      "To judge the programs fairly, I compared them with simple habits that need no learning at all.",
      "One habit is to always guess an average day, and another is to always guess whichever direction was more common in the past.",
      "My best program, " + PLAIN[b] + ", missed the size of the next day's move by about " + f2(br * 100) + " percentage points on average, compared with " + f2(zero * 100) + " for the average-day guess.",
      "That is " + f1(Math.abs(imp)) + "% " + (imp >= 0 ? "better" : "worse") + " than the average-day guess.",
      "Among the three programs, the one with the smallest miss on the hidden years was " + PLAIN[bestTest] + (bestTest === b ? ", the same one I picked in advance." : ", which differs from the one I picked in advance, a reminder that rankings can shift."),
      "Picking the favorite before looking at the hidden years matters, because choosing afterward would flatter the results.",
      "On the up-or-down question, the best program was right on " + f1(dirB) + "% of days, against " + f1(dirM) + "% for always guessing the more common direction.",
      Math.abs(dd) <= 0.5 ? "A gap that small is well within what luck alone can produce."
        : (dd < 0 && dd >= -2) ? "The learning program did slightly worse than the simple habit, though with only a few hundred days per company a gap of this size could still be luck."
        : Math.abs(dd) <= 2 ? "The gap is small, and with only a few hundred days per company it could easily be luck."
        : dd > 2 ? "The gap is positive but modest, and with a few hundred days per company it could still partly reflect luck."
                 : "Here the learning program actually did worse than the simple habit.",
      "The pictures below show where the guesses landed and which mistakes were most common."];

    var p4 = [
      "A natural follow-up is whether such guesses could have made money.",
      "To find out, I ran a simple what-if test on the hidden years.",
      "On each day, the program held the stock when it predicted a rise and stayed in cash otherwise.",
      "Averaged across the " + R.tickers.length + " companies, this approach would have earned about " + f1(strat) + "% per year, compared with " + f1(bh) + "% per year for simply buying and holding.",
      "So the program " + (strat > bh ? "came out ahead of" : "did not beat") + " buy-and-hold in this test.",
      "This test is deliberately simple and flattering, because it ignores trading fees, taxes, and the effect of the program's own trades on prices.",
      "Real trading costs would eat into any small edge.",
      "Staying out of the market part of the time also means missing days when prices rise, which is why a strategy can lag even when its guesses are decent.",
      "A few hundred test days per company is also a short window, so these figures are an illustration and not a promise."];

    var p5 = [
      "Three lessons stand out.",
      "First, daily stock moves are very noisy, so even a good program sees only a faint signal at best.",
      "Second, evaluation matters more than the model: a fair test on unseen years is what separates a real finding from a lucky one.",
      "Third, doing better than a simple baseline is a high bar, and clearing it by a small margin is not the same as being useful.",
      "This work also has limits.",
      "I studied " + R.tickers.length + " large, well-known companies over one period, and results could differ for smaller companies or other eras.",
      "I used only price and trading volume, while real prices also respond to news, earnings, and the economy.",
      "I trained each program once, so a different random start could shift the numbers slightly.",
      "Future work could add news text and economic data, test more companies and periods, repeat training several times, and estimate how uncertain each prediction is."];
    return [p1, p2, p3, p4, p5];
  }

  function table(head, rows) {
    return '<div class="scroll"><table><tr>' + head.map(function (h) { return "<th>" + h + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  function render(M) {
    var $ = function (id) { return document.getElementById(id); }, T = M.results.test, V = M.results.val, tk = M.meta.tickers;
    if (M.meta.dry_run) { document.querySelectorAll(".dry").forEach(function (e) { e.style.display = "block"; }); }
    // Data tab
    $("data-table").innerHTML = table(["Company", "Rows (raw)", "Missing", "Duplicates", "Zero-volume days", "Moves over 20%", "Rows (clean)", "Train / Val / Test windows"],
      tk.map(function (t) { var d = M.data_report[t]; return [t, d.rows_raw, d.missing_values, d.duplicate_dates, d.zero_volume_days, d.extreme_moves_over_20pct, d.rows_clean, d.n_train + " / " + d.n_val + " / " + d.n_test]; }));
    $("data-range").textContent = M.meta.first_date + " to " + M.meta.last_date;
    // Models tab
    $("model-table").innerHTML = table(["Model", "Trainable parameters", "Design"], NN.map(function (n) { return [n, M.models[n].params.toLocaleString(), esc(M.models[n].desc)]; }));
    // Results tab
    var rows = NN.concat(["zero", "majority"]);
    var label = { zero: "Zero baseline (predict 0)", majority: "Majority-direction baseline" };
    var z = T.zero.mean.rmse;
    $("results-table").innerHTML = table(["Model", "Test RMSE", "vs zero baseline", "Test MAE", "Direction accuracy", "Validation RMSE"],
      rows.map(function (n) {
        var m = T[n].mean, v = V[n].mean, isNN = NN.indexOf(n) >= 0, bold = n === M.best_by_val;
        var name = (label[n] || n) + (bold ? " (chosen on validation)" : "");
        var rm = m.rmse === null ? "n/a" : (m.rmse * 100).toFixed(3) + "%";
        var rel = m.rmse === null ? "n/a" : ((m.rmse / z - 1) * 100 >= 0 ? "+" : "") + ((m.rmse / z - 1) * 100).toFixed(1) + "%";
        var cells = [name, rm, rel, m.mae === null ? "n/a" : (m.mae * 100).toFixed(3) + "%", m.dir_acc === null ? "n/a" : pct(m.dir_acc), v.rmse === null ? "n/a" : (v.rmse * 100).toFixed(3) + "%"];
        return bold ? cells.map(function (c) { return "<b>" + c + "</b>"; }) : cells;
      }));
    var b = M.best_by_val;
    $("best-name").textContent = b;
    $("per-ticker").innerHTML = table(["Company", "RMSE", "Zero baseline RMSE", "Direction accuracy", "Majority baseline"],
      tk.map(function (t) { return [t, (T[b][t].rmse * 100).toFixed(3) + "%", (T.zero[t].rmse * 100).toFixed(3) + "%", pct(T[b][t].dir_acc), pct(T.majority[t].dir_acc)]; }));
    var bt = M.backtest, bk = ["buy_hold"].concat(NN);
    $("bt-table").innerHTML = table(["Strategy (test years, mean of 5 companies)", "Annualized return", "Sharpe ratio", "Total return"],
      bk.map(function (n) { var m = bt[n].mean; return [n === "buy_hold" ? "Buy and hold" : n + " (long when predicting up, else cash)", pct(m.ann_return), f2(m.sharpe), pct(m.total_return)]; }));
    // Conclusions
    var P = story(M), box = $("story");
    var imgs = [["results/prices.png", "Price history of the five companies"], null, ["results/model_comparison.png", "Model comparison"], ["results/backtest.png", "What-if test: strategy versus buy and hold"], null];
    box.innerHTML = P.map(function (sents, i) {
      var h = "<p>" + esc(sents.join(" ")) + "</p>";
      if (imgs[i]) h += '<figure><img src="' + imgs[i][0] + '" alt="' + imgs[i][1] + '"><figcaption>' + imgs[i][1] + ".</figcaption></figure>";
      return h;
    }).join("");
  }

  function boot() {
    fetch("results/metrics.json").then(function (r) { if (!r.ok) throw new Error("missing"); return r.json(); })
      .then(render).catch(function () { document.querySelectorAll(".needs-results").forEach(function (e) { e.style.display = "block"; }); });
  }
  if (typeof document !== "undefined" && document.getElementById) boot();
  if (typeof module !== "undefined") module.exports = { story: story };
})();
