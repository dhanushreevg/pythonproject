(() => {
  "use strict";

  const page = document.body.dataset.page;
  const state = {
    settings: null,
    stream: null,
    cameraToken: null,
    frameTimer: null,
    demoTimer: null,
    frameBusy: false,
    monitoringMode: "demo",
    monitoring: false,
    historyItems: [],
    analyticsItems: [],
  };
  const defaults = {
    sensitivity: "75",
    detection_interval: "1000",
    classes: [
      { name: "Person Detection", enabled: true },
      { name: "Vehicle Detection", enabled: true },
      { name: "Animal Detection", enabled: false },
      { name: "Other Object Detection", enabled: true },
    ],
  };

  async function api(url, options = {}) {
    const headers = { Accept: "application/json", ...options.headers };
    if (options.body && !(options.body instanceof Blob)) {
      headers["Content-Type"] = "application/json";
    }
    const response = await fetch(url, { ...options, headers });
    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new Error(`The server returned an unreadable response (${response.status}).`);
    }
    if (!response.ok || payload.ok !== true) {
      throw new Error(payload?.error?.message || `Request failed (${response.status}).`);
    }
    return payload.data;
  }

  function notice(id, message, level = "info") {
    const element = document.getElementById(id);
    if (!element) return;
    element.textContent = message;
    element.dataset.level = level;
  }

  let toastTimer;
  function toast(message) {
    const element = document.getElementById("toast");
    if (!element) return;
    element.textContent = message;
    element.classList.add("is-visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => element.classList.remove("is-visible"), 3200);
  }

  function formatTime(value, options = {}) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return new Intl.DateTimeFormat(undefined, {
      dateStyle: options.dateOnly ? "medium" : undefined,
      timeStyle: options.dateOnly ? undefined : "medium",
      ...(options.short ? { dateStyle: "short", timeStyle: "short" } : {}),
    }).format(date);
  }

  function updateClock() {
    const clock = document.getElementById("app-clock");
    if (clock) {
      clock.textContent = new Intl.DateTimeFormat(undefined, {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      }).format(new Date());
    }
  }

  function eventSource(item) {
    const wrapper = document.createElement("span");
    wrapper.className = "event-source";
    wrapper.append(document.createTextNode(item.source || "Unknown"));
    if (item.sample) {
      const badge = document.createElement("span");
      badge.className = "sample-tag";
      badge.textContent = "Demo";
      wrapper.append(badge);
    }
    return wrapper;
  }

  function appendCell(row, value, className = "") {
    const cell = document.createElement("td");
    if (className) cell.className = className;
    if (value instanceof Node) cell.append(value);
    else cell.textContent = value == null ? "—" : String(value);
    row.append(cell);
    return cell;
  }

  function fillEventTable(body, items, columns, emptyMessage) {
    if (!body) return;
    body.replaceChildren();
    if (!items.length) {
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = columns;
      cell.className = "empty-state";
      cell.textContent = emptyMessage;
      row.append(cell);
      body.append(row);
    }
  }

  function showEventDetails(item) {
    const dialog = document.getElementById("event-dialog");
    const details = document.getElementById("event-details");
    if (!dialog || !details) return;
    details.replaceChildren();
    const values = [
      ["Event ID", item.id],
      ["Recorded at", formatTime(item.timestamp)],
      ["Category", item.kind],
      ["Source", item.source],
      ["Motion area", `${Number(item.area_pixels || 0).toLocaleString()} pixels`],
      ["Bounding box", JSON.stringify(item.bounding_box || {})],
      ["Record type", item.sample ? "Demo sample" : "Recorded event"],
    ];
    for (const [label, value] of values) {
      const entry = document.createElement("div");
      const term = document.createElement("dt");
      const detail = document.createElement("dd");
      term.textContent = label;
      detail.textContent = value == null ? "—" : String(value);
      entry.append(term, detail);
      details.append(entry);
    }
    dialog.showModal();
  }

  function setDataNotice(id, source) {
    if (source === "sample") {
      notice(id, "DEMO DATA — seeded or simulated motion records are illustrative and are not camera detections.");
    } else if (source === "mixed") {
      notice(id, "MIXED DATA — stored local camera records and clearly tagged demo records are shown together.");
    } else if (source === "local-camera") {
      notice(id, "LOCAL CAMERA DATA — motion regions were detected locally. No video or images are stored.");
    } else if (source === "recorded") {
      notice(id, "RECORDED DATA — event metadata was submitted to this local application; no object classification is inferred.");
    } else {
      notice(id, "No stored motion events yet. Start demo mode or explicitly enable a browser camera.");
    }
  }

  function renderBarChart(container, entries, valueKey, labelKey, options = {}) {
    if (!container) return;
    container.replaceChildren();
    const maximum = Math.max(1, ...entries.map((entry) => Number(entry[valueKey]) || 0));
    for (const [index, entry] of entries.entries()) {
      const column = document.createElement("div");
      column.className = "bar-column";
      const bar = document.createElement("i");
      const count = Number(entry[valueKey]) || 0;
      bar.style.height = count ? `${Math.max(5, (count / maximum) * 100)}%` : "0%";
      bar.title = `${entry[labelKey]}: ${count} event${count === 1 ? "" : "s"}`;
      const label = document.createElement("small");
      const every = options.every || 6;
      label.textContent = index % every === 0 ? String(entry[labelKey]).slice(0, 5) : "";
      column.append(bar, label);
      container.append(column);
    }
  }

  function renderDailyChart(container, entries) {
    if (!container) return;
    container.replaceChildren();
    const maximum = Math.max(1, ...entries.map((entry) => Number(entry.count) || 0));
    for (const entry of entries) {
      const row = document.createElement("div");
      row.className = "daily-row";
      const label = document.createElement("span");
      label.textContent = formatTime(`${entry.date}T12:00:00Z`, { dateOnly: true });
      const track = document.createElement("div");
      track.className = "daily-track";
      const fill = document.createElement("i");
      const count = Number(entry.count) || 0;
      fill.style.width = `${count ? Math.max(2, (count / maximum) * 100) : 0}%`;
      track.append(fill);
      const value = document.createElement("strong");
      value.textContent = String(count);
      row.append(label, track, value);
      container.append(row);
    }
  }

  async function loadDashboard() {
    const [summary, analytics, detectionData] = await Promise.all([
      api("/api/summary"),
      api("/api/analytics"),
      api("/api/detections?limit=8&sort=newest"),
    ]);
    document.getElementById("summary-total").textContent = Number(summary.total_motion_events).toLocaleString();
    document.getElementById("summary-today").textContent = Number(summary.events_today).toLocaleString();
    document.getElementById("summary-date").textContent = `UTC · ${new Date().toISOString().slice(0, 10)}`;
    const active = Number(summary.active_cameras) > 0;
    document.getElementById("summary-camera").textContent = active ? "Active" : "Off";
    document.getElementById("summary-camera-note").textContent = active ? "Browser camera session running" : "No camera currently active";
    const mode = summary.data_source === "local-camera"
      ? "Local camera"
      : summary.data_source === "mixed"
        ? "Mixed records"
        : summary.data_source === "recorded"
          ? "Recorded events"
          : summary.data_source === "empty"
            ? "No events"
            : "Demo data";
    document.getElementById("summary-status").textContent = mode;
    setDataNotice("data-notice", summary.data_source);
    renderBarChart(document.getElementById("dashboard-hourly-chart"), summary.events_by_hour, "count", "hour");
    renderDailyChart(document.getElementById("dashboard-daily-chart"), analytics.weekly_activity);
    const body = document.getElementById("recent-events");
    fillEventTable(body, detectionData.items, 5, "No motion events recorded yet.");
    for (const item of detectionData.items) {
      const row = document.createElement("tr");
      appendCell(row, formatTime(item.timestamp));
      appendCell(row, item.kind);
      appendCell(row, eventSource(item));
      appendCell(row, `${Number(item.area_pixels || 0).toLocaleString()} px`);
      const action = document.createElement("button");
      action.className = "table-action";
      action.type = "button";
      action.textContent = "Details";
      action.addEventListener("click", () => showEventDetails(item));
      appendCell(row, action);
      body.append(row);
    }
  }

  function selectedMode(mode) {
    if (state.monitoring) return;
    state.monitoringMode = mode;
    document.getElementById("mode-demo").classList.toggle("is-selected", mode === "demo");
    document.getElementById("mode-demo").setAttribute("aria-pressed", String(mode === "demo"));
    document.getElementById("mode-camera").classList.toggle("is-selected", mode === "camera");
    document.getElementById("mode-camera").setAttribute("aria-pressed", String(mode === "camera"));
    document.getElementById("demo-stage").hidden = mode !== "demo";
    document.getElementById("camera-stage").hidden = mode !== "camera";
    document.getElementById("start-demo").hidden = mode !== "demo";
    document.getElementById("start-camera").hidden = mode !== "camera";
    document.getElementById("camera-message").textContent = mode === "demo"
      ? "Demo mode is ready. This does not access a camera."
      : "Camera access will be requested only after you press Start camera.";
  }

  function setLiveState(label, active = false, error = false) {
    state.monitoring = active;
    const stateTag = document.getElementById("live-state");
    stateTag.textContent = label.toUpperCase();
    stateTag.dataset.state = error ? "error" : active ? "active" : "";
    document.getElementById("stop-monitoring").disabled = !active;
    document.getElementById("start-demo").disabled = active;
    document.getElementById("start-camera").disabled = active;
    document.getElementById("mode-demo").disabled = active;
    document.getElementById("mode-camera").disabled = active;
    document.getElementById("motion-state").textContent = active ? "Monitoring for frame changes" : "Waiting to start";
    document.getElementById("demo-stage").dataset.running = String(active && state.monitoringMode === "demo");
  }

  async function loadLive() {
    const [status, events] = await Promise.all([
      api("/api/status"),
      api("/api/detections?limit=8&sort=newest"),
    ]);
    setDataNotice("camera-message", events.data_source);
    if (status.camera.capture_active && !state.cameraToken) {
      document.getElementById("camera-message").textContent = "A camera session is active in another page or tab.";
    }
    const last = events.items[0];
    document.getElementById("last-motion-time").textContent = last ? formatTime(last.timestamp) : "No motion event recorded";
    const body = document.getElementById("live-events");
    fillEventTable(body, events.items, 4, "No motion events have been recorded.");
    for (const item of events.items) {
      const row = document.createElement("tr");
      appendCell(row, formatTime(item.timestamp));
      appendCell(row, item.kind);
      appendCell(row, eventSource(item));
      appendCell(row, `${Number(item.area_pixels || 0).toLocaleString()} px`);
      body.append(row);
    }
  }

  async function loadSettings() {
    const data = await api("/api/settings");
    state.settings = data.settings;
    const sensitivity = document.getElementById("sensitivity-input");
    sensitivity.value = state.settings.sensitivity;
    document.getElementById("sensitivity-value").value = state.settings.sensitivity;
    document.getElementById("interval-input").value = state.settings.detection_interval;
    for (const input of document.querySelectorAll("[data-class-toggle]")) {
      const setting = state.settings.classes.find((item) => item.name === input.dataset.classToggle);
      input.checked = Boolean(setting?.enabled);
    }
    notice("settings-notice", "Preferences loaded from SQLite. These controls do not enable AI object detection.");
  }

  function readSettingsForm() {
    const sensitivity = document.getElementById("sensitivity-input").value;
    const detectionInterval = document.getElementById("interval-input").value;
    if (!/^(?:[1-9]\d?|100)$/.test(sensitivity) || Number(sensitivity) < 10) {
      throw new Error("Sensitivity must be between 10 and 100.");
    }
    if (!["250", "500", "1000", "2000", "5000"].includes(detectionInterval)) {
      throw new Error("Choose a supported detection interval.");
    }
    return {
      sensitivity,
      detection_interval: detectionInterval,
      classes: [...document.querySelectorAll("[data-class-toggle]")].map((input) => ({
        name: input.dataset.classToggle,
        enabled: input.checked,
      })),
    };
  }

  async function saveSettings(event) {
    event.preventDefault();
    try {
      const settings = readSettingsForm();
      const data = await api("/api/settings", { method: "POST", body: JSON.stringify(settings) });
      state.settings = data.settings;
      notice("settings-notice", "Preferences saved to SQLite. They remain demonstration settings only.", "success");
      toast("Settings saved.");
    } catch (error) {
      notice("settings-notice", error.message, "error");
    }
  }

  async function resetSettings() {
    try {
      const data = await api("/api/settings", { method: "POST", body: JSON.stringify(defaults) });
      state.settings = data.settings;
      await loadSettings();
      toast("Settings reset to defaults.");
    } catch (error) {
      notice("settings-notice", error.message, "error");
    }
  }

  function historyParams() {
    const params = new URLSearchParams({ limit: "100000", sort: document.getElementById("history-sort").value });
    const query = document.getElementById("history-search").value.trim();
    const category = document.getElementById("history-category").value;
    const start = document.getElementById("history-start").value;
    const end = document.getElementById("history-end").value;
    if (query) params.set("q", query);
    if (category) params.set("category", category);
    if (start) params.set("start", start);
    if (end) params.set("end", end);
    return params;
  }

  function renderHistory(items) {
    const body = document.getElementById("history-events");
    fillEventTable(body, items, 6, "No stored motion events match these filters.");
    for (const item of items) {
      const row = document.createElement("tr");
      appendCell(row, formatTime(item.timestamp));
      appendCell(row, item.kind);
      appendCell(row, eventSource(item));
      appendCell(row, `${Number(item.area_pixels || 0).toLocaleString()} px`);
      const details = document.createElement("button");
      details.className = "table-action";
      details.type = "button";
      details.textContent = "View details";
      details.addEventListener("click", () => showEventDetails(item));
      appendCell(row, details);
      const remove = document.createElement("button");
      remove.className = "table-action";
      remove.type = "button";
      remove.textContent = "Delete";
      remove.setAttribute("aria-label", `Delete event ${item.id}`);
      remove.addEventListener("click", async () => {
        try {
          await api(`/api/detections/${encodeURIComponent(item.id)}`, { method: "DELETE" });
          toast("Event deleted.");
          await loadHistory();
        } catch (error) {
          notice("history-notice", error.message, "error");
        }
      });
      appendCell(row, remove);
      body.append(row);
    }
    document.getElementById("history-count").textContent = `${items.length.toLocaleString()} record${items.length === 1 ? "" : "s"}`;
  }

  async function loadHistory() {
    try {
      const data = await api(`/api/detections?${historyParams()}`);
      state.historyItems = data.items;
      renderHistory(data.items);
      setDataNotice("history-notice", data.data_source);
      if (data.total > data.items.length) {
        notice("history-notice", `${data.items.length.toLocaleString()} of ${data.total.toLocaleString()} records shown. Refine the filters to narrow the results.`);
      }
      return true;
    } catch (error) {
      notice("history-notice", error.message, "error");
      return false;
    }
  }

  async function clearHistory() {
    if (!window.confirm("Delete every stored motion event, including demo samples? This cannot be undone.")) return;
    try {
      const data = await api("/api/detections", { method: "DELETE" });
      toast(`${Number(data.deleted).toLocaleString()} event records deleted.`);
      await loadHistory();
    } catch (error) {
      notice("history-notice", error.message, "error");
    }
  }

  function csvEscape(value) {
    const text = value == null ? "" : String(value);
    return `"${text.replaceAll('"', '""')}"`;
  }

  function downloadCsv(filename, headers, rows) {
    const content = [headers, ...rows].map((row) => row.map(csvEscape).join(",")).join("\r\n");
    const blob = new Blob([`\uFEFF${content}`], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    const objectUrl = URL.createObjectURL(blob);
    link.href = objectUrl;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }

  function exportHistory() {
    const rows = state.historyItems.map((item) => [
      item.id, item.timestamp, item.kind, item.source, item.area_pixels,
      JSON.stringify(item.bounding_box || {}), item.sample ? "demo" : "recorded",
    ]);
    downloadCsv("motionai-detection-history.csv", ["id", "timestamp", "category", "source", "area_pixels", "bounding_box", "record_type"], rows);
    toast(`Exported ${rows.length} event records.`);
  }

  function analyticsParams() {
    const params = new URLSearchParams();
    const start = document.getElementById("analytics-start").value;
    const end = document.getElementById("analytics-end").value;
    if (start) params.set("start", start);
    if (end) params.set("end", end);
    return params.toString();
  }

  async function loadAnalytics() {
    try {
      const query = analyticsParams();
      const data = await api(`/api/analytics${query ? `?${query}` : ""}`);
      state.analyticsItems = data;
      document.getElementById("analytics-total").textContent = Number(data.total_events).toLocaleString();
      document.getElementById("analytics-range-label").textContent = `${data.start} — ${data.end}${data.sample_data ? " · demo records included" : ""}`;
      const activeDay = [...data.daily_activity].sort((a, b) => b.count - a.count)[0];
      document.getElementById("analytics-active-day").textContent = activeDay?.count ? formatTime(`${activeDay.date}T12:00:00Z`, { dateOnly: true }) : "—";
      const topCategory = [...data.category_distribution].sort((a, b) => b.count - a.count)[0];
      document.getElementById("analytics-top-category").textContent = topCategory?.category || "—";
      renderDailyChart(document.getElementById("analytics-daily-chart"), data.weekly_activity);
      renderBarChart(document.getElementById("analytics-hourly-chart"), data.hourly_activity, "count", "hour");
      const categories = document.getElementById("analytics-categories");
      categories.replaceChildren();
      const max = Math.max(1, ...data.category_distribution.map((item) => item.count));
      if (!data.category_distribution.length) {
        const empty = document.createElement("p");
        empty.className = "empty-state";
        empty.textContent = "No event categories recorded in this date range.";
        categories.append(empty);
      } else {
        for (const item of data.category_distribution) {
          const row = document.createElement("div");
          row.className = "category-row";
          const label = document.createElement("span");
          label.textContent = item.category;
          const track = document.createElement("div");
          track.className = "category-track";
          const fill = document.createElement("i");
          fill.style.width = `${(item.count / max) * 100}%`;
          track.append(fill);
          const count = document.createElement("strong");
          count.textContent = String(item.count);
          row.append(label, track, count);
          categories.append(row);
        }
      }
      setDataNotice("analytics-notice", data.data_source);
      return true;
    } catch (error) {
      notice("analytics-notice", error.message, "error");
      return false;
    }
  }

  async function exportAnalytics() {
    try {
      const params = new URLSearchParams(analyticsParams());
      params.set("limit", "100000");
      const data = await api(`/api/detections?${params}`);
      const rows = data.items.map((item) => [
        item.id, item.timestamp, item.kind, item.source, item.area_pixels,
        JSON.stringify(item.bounding_box || {}), item.sample ? "demo" : "recorded",
      ]);
      downloadCsv("motionai-analytics-report.csv", ["id", "timestamp", "category", "source", "area_pixels", "bounding_box", "record_type"], rows);
      toast(`Exported ${rows.length} stored records.`);
    } catch (error) {
      notice("analytics-notice", error.message, "error");
    }
  }

  function formatUptime(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    const days = Math.floor(total / 86400);
    const hours = Math.floor((total % 86400) / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    return `${days ? `${days}d ` : ""}${hours}h ${minutes}m`;
  }

  async function loadTelemetry() {
    try {
      const data = await api("/api/system-status");
      document.getElementById("telemetry-app-status").textContent = data.application.status;
      document.getElementById("telemetry-uptime").textContent = `Uptime ${formatUptime(data.application.uptime_seconds)}`;
      const cpuUsage = data.system.cpu.usage_percent;
      document.getElementById("telemetry-cpu").textContent = cpuUsage == null ? "—" : `${cpuUsage}%`;
      document.getElementById("telemetry-cpu-note").textContent = cpuUsage == null
        ? (data.system.cpu.available ? "Load average available; sampling CPU counters" : "CPU usage is unavailable on this host")
        : `${data.system.cpu.cpu_count || "?"} logical CPUs`;
      document.getElementById("telemetry-cpu-meter").style.width = cpuUsage == null ? "0%" : `${cpuUsage}%`;
      const memory = data.system.memory.process_rss_mb;
      document.getElementById("telemetry-memory").textContent = memory == null ? "Unavailable" : `${memory} MB`;
      document.getElementById("telemetry-events").textContent = Number(data.motion_event_count).toLocaleString();
      document.getElementById("telemetry-activity").textContent = data.last_activity_at
        ? `Last activity ${formatTime(data.last_activity_at, { short: true })}`
        : "No motion events recorded";
      document.getElementById("telemetry-health").textContent = data.database.status.toUpperCase();
      document.getElementById("telemetry-health").dataset.state = "active";
      document.getElementById("telemetry-python").textContent = data.application.python_version;
      document.getElementById("telemetry-database").textContent = `${data.database.engine} · ${Number(data.database.motion_events).toLocaleString()} records`;
      document.getElementById("telemetry-camera").textContent = data.camera.capture_active ? data.camera.state : "Off";
      document.getElementById("telemetry-updated").textContent = formatTime(data.timestamp);
      const body = document.getElementById("telemetry-events");
      fillEventTable(body, data.events, 4, "No system events have been recorded.");
      for (const event of data.events) {
        const row = document.createElement("tr");
        appendCell(row, formatTime(event.timestamp));
        appendCell(row, event.level);
        appendCell(row, event.type);
        appendCell(row, event.message);
        body.append(row);
      }
      notice("telemetry-notice", "System readings are collected locally. Decorative signal animation is not a sensor reading.");
      return true;
    } catch (error) {
      notice("telemetry-notice", error.message, "error");
      document.getElementById("telemetry-health").dataset.state = "error";
      return false;
    }
  }

  async function createDemoEvent() {
    const data = await api("/api/detections", {
      method: "POST",
      body: JSON.stringify({
        kind: "motion",
        area_pixels: 250 + Math.floor(Math.random() * 900),
        source: "demo simulation",
      }),
    });
    const stamp = document.getElementById("last-motion-time");
    if (stamp) stamp.textContent = formatTime(data.item.timestamp);
    await loadLive();
  }

  async function startDemo() {
    try {
      await loadSettingsIfNeeded();
      setLiveState("Demo running", true);
      document.getElementById("motion-state").textContent = "Simulated motion activity";
      document.getElementById("camera-message").textContent = "DEMO — simulated motion records are being saved. No camera is accessed.";
      await createDemoEvent();
      const interval = Math.max(3000, Number(state.settings.detection_interval) * 3);
      state.demoTimer = setInterval(() => {
        createDemoEvent().catch((error) => {
          notice("camera-message", error.message, "error");
          stopMonitoring();
        });
      }, interval);
    } catch (error) {
      notice("camera-message", error.message, "error");
      setLiveState("Unavailable", false, true);
    }
  }

  async function loadSettingsIfNeeded() {
    if (!state.settings) {
      const data = await api("/api/settings");
      state.settings = data.settings;
    }
  }

  async function sendCameraFrame() {
    if (!state.stream || !state.cameraToken || state.frameBusy) return;
    const video = document.getElementById("camera-preview");
    const canvas = document.getElementById("frame-canvas");
    if (!video.videoWidth || !video.videoHeight) return;
    state.frameBusy = true;
    try {
      const width = Math.min(640, video.videoWidth);
      const height = Math.round(video.videoHeight * (width / video.videoWidth));
      canvas.width = width;
      canvas.height = height;
      canvas.getContext("2d", { alpha: false }).drawImage(video, 0, 0, width, height);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.72));
      if (!blob) throw new Error("The browser could not capture a camera frame.");
      const result = await api("/api/camera/frame", {
        method: "POST",
        headers: {
          "Content-Type": "image/jpeg",
          "X-MotionAI-Session": state.cameraToken,
        },
        body: blob,
      });
      const status = document.getElementById("motion-state");
      status.textContent = result.motion_detected ? "Motion detected" : "No motion detected";
      if (result.event) {
        document.getElementById("last-motion-time").textContent = formatTime(result.event.timestamp);
        await loadLive();
      }
    } catch (error) {
      notice("camera-message", error.message, "error");
      await stopMonitoring();
    } finally {
      state.frameBusy = false;
    }
  }

  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      notice("camera-message", "Camera access is not available in this browser. You can still use demo mode.", "error");
      setLiveState("Unavailable", false, true);
      return;
    }
    try {
      await loadSettingsIfNeeded();
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
      state.stream = stream;
      const camera = await api("/api/camera/start", {
        method: "POST",
        body: JSON.stringify({
          permission_granted: true,
          var_threshold: Math.max(5, 105 - Number(state.settings.sensitivity)),
          min_area: 500,
        }),
      });
      state.cameraToken = camera.session_token;
      const video = document.getElementById("camera-preview");
      video.srcObject = stream;
      await video.play();
      document.getElementById("camera-placeholder").hidden = true;
      document.getElementById("camera-message").textContent = "LOCAL CAMERA — frames are processed in memory and are not stored.";
      setLiveState("Camera running", true);
      state.frameTimer = setInterval(sendCameraFrame, Number(state.settings.detection_interval));
    } catch (error) {
      let cleanupMessage = "";
      if (state.cameraToken) {
        try {
          await api("/api/camera/stop", {
            method: "POST",
            body: JSON.stringify({ session_token: state.cameraToken }),
          });
        } catch (cleanupError) {
          cleanupMessage = ` Server session cleanup also failed: ${cleanupError.message}`;
        }
        state.cameraToken = null;
      }
      if (state.stream) {
        for (const track of state.stream.getTracks()) track.stop();
        state.stream = null;
      }
      const message = error.name === "NotAllowedError" || error.name === "PermissionDeniedError"
        ? "Camera permission was denied. Allow access in your browser settings or use demo mode."
        : error.name === "NotFoundError"
          ? "No camera is available. You can still use demo mode."
          : error.message || "The camera could not be started. You can still use demo mode.";
      notice("camera-message", `${message}${cleanupMessage}`, "error");
      setLiveState("Camera unavailable", false, true);
    }
  }

  async function stopMonitoring() {
    clearInterval(state.demoTimer);
    clearInterval(state.frameTimer);
    state.demoTimer = null;
    state.frameTimer = null;
    if (state.stream) {
      for (const track of state.stream.getTracks()) track.stop();
      state.stream = null;
    }
    const video = document.getElementById("camera-preview");
    if (video) video.srcObject = null;
    const placeholder = document.getElementById("camera-placeholder");
    if (placeholder) placeholder.hidden = false;
    const token = state.cameraToken;
    state.cameraToken = null;
    if (token) {
      try {
        await api("/api/camera/stop", {
          method: "POST",
          body: JSON.stringify({ session_token: token }),
        });
      } catch (error) {
        notice("camera-message", `Camera tracks stopped, but the server session could not be updated: ${error.message}`, "error");
      }
    }
    setLiveState("Stopped", false);
    await loadLive().catch((error) => notice("camera-message", error.message, "error"));
  }

  async function refreshPage() {
    try {
      let result;
      if (page === "dashboard") result = await loadDashboard();
      else if (page === "live") result = await loadLive();
      else if (page === "configuration") result = await loadSettings();
      else if (page === "history") result = await loadHistory();
      else if (page === "analytics") result = await loadAnalytics();
      else if (page === "telemetry") result = await loadTelemetry();
      if (result === false) return;
      toast("Information refreshed.");
    } catch (error) {
      const noticeId = {
        dashboard: "data-notice",
        live: "camera-message",
        configuration: "settings-notice",
        history: "history-notice",
        analytics: "analytics-notice",
        telemetry: "telemetry-notice",
      }[page];
      notice(noticeId, error.message, "error");
    }
  }

  function initializePage() {
    const loaders = {
      dashboard: loadDashboard,
      live: loadLive,
      configuration: loadSettings,
      history: loadHistory,
      analytics: loadAnalytics,
      telemetry: loadTelemetry,
    };
    loaders[page]?.().catch((error) => {
      const noticeId = {
        dashboard: "data-notice",
        live: "camera-message",
        configuration: "settings-notice",
        history: "history-notice",
        analytics: "analytics-notice",
        telemetry: "telemetry-notice",
      }[page];
      notice(noticeId, error.message, "error");
    });
    document.getElementById("page-refresh")?.addEventListener("click", refreshPage);
    document.getElementById("dialog-close")?.addEventListener("click", () => document.getElementById("event-dialog").close());
    document.getElementById("event-dialog")?.addEventListener("click", (event) => {
      if (event.target === event.currentTarget) event.currentTarget.close();
    });

    if (page === "live") {
      document.getElementById("mode-demo").addEventListener("click", () => selectedMode("demo"));
      document.getElementById("mode-camera").addEventListener("click", () => selectedMode("camera"));
      document.getElementById("start-demo").addEventListener("click", startDemo);
      document.getElementById("start-camera").addEventListener("click", startCamera);
      document.getElementById("stop-monitoring").addEventListener("click", stopMonitoring);
      selectedMode("demo");
    }
    if (page === "configuration") {
      document.getElementById("settings-form").addEventListener("submit", saveSettings);
      document.getElementById("reset-settings").addEventListener("click", resetSettings);
      document.getElementById("sensitivity-input").addEventListener("input", (event) => {
        document.getElementById("sensitivity-value").value = event.target.value;
      });
    }
    if (page === "history") {
      document.getElementById("history-apply").addEventListener("click", loadHistory);
      document.getElementById("history-category").addEventListener("change", loadHistory);
      document.getElementById("history-sort").addEventListener("change", loadHistory);
      document.getElementById("history-export").addEventListener("click", exportHistory);
      document.getElementById("history-clear").addEventListener("click", clearHistory);
      let searchDelay;
      document.getElementById("history-search").addEventListener("input", () => {
        clearTimeout(searchDelay);
        searchDelay = setTimeout(loadHistory, 250);
      });
    }
    if (page === "analytics") {
      document.getElementById("analytics-apply").addEventListener("click", loadAnalytics);
      document.getElementById("analytics-export").addEventListener("click", exportAnalytics);
    }
    if (page === "telemetry") {
      document.getElementById("telemetry-refresh").addEventListener("click", loadTelemetry);
    }
  }

  window.addEventListener("pagehide", () => {
    clearInterval(state.demoTimer);
    clearInterval(state.frameTimer);
    if (state.stream) {
      for (const track of state.stream.getTracks()) track.stop();
    }
    if (state.cameraToken) {
      fetch("/api/camera/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ session_token: state.cameraToken }),
        keepalive: true,
      }).catch(() => {});
    }
  });

  updateClock();
  setInterval(updateClock, 1000);
  initializePage();
})();
