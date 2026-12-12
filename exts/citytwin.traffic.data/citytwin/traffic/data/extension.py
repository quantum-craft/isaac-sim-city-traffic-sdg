"""Traffic Data panel.

The panel and the simulation never call each other. Both work on the USD stage:
  - the Behavior Script (city/traffic_behavior.py) writes detector readings and its own counters to
    attributes under /World/TrafficData
  - this panel reads those attributes twice a second and writes the configuration attributes
    (data:mode, data:flowScale, data:frameSeconds, data:overlay) that the script reads
So any other tool that can open the stage sees the same values.
"""
import omni.ext
import omni.kit.app
import omni.ui as ui
import omni.usd
from pxr import UsdGeom

ROOT = "/World/TrafficData"
MODES = ["replay", "live", "off"]
ARROW = {(1, 0): "E", (-1, 0): "W", (0, 1): "N", (0, -1): "S"}
COLS = (("Road", 170), ("Dir", 40), ("pcu/min", 80), ("km/h", 60), ("occ %", 60), ("sim/min", 70))
GREY, GREEN, AMBER, RED = 0xFF909090, 0xFF40C040, 0xFF20B0F0, 0xFF3030E0   # ABGR


class TrafficDataExtension(omni.ext.IExt):
    def on_startup(self, ext_id):
        self._rows, self._status, self._key, self._tick = [], {}, None, 0
        self._window = ui.Window("Traffic Data", width=560, height=760)
        self._window.frame.set_build_fn(self._build)
        self._sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_update, name="citytwin.traffic.data")

    def on_shutdown(self):
        self._sub = None
        if self._window:
            self._window.destroy()
        self._window = None

    # ------------------------------------------------------------ stage access
    def _root(self):
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(ROOT) if stage else None
        return prim if prim else None

    @staticmethod
    def _get(prim, name, default=None):
        attr = prim.GetAttribute(name)
        v = attr.Get() if attr else None
        return default if v is None else v

    def _set(self, name, value):
        root = self._root()
        if root and root.GetAttribute(name):
            root.GetAttribute(name).Set(value)

    def _stations(self, root):
        group = root.GetStage().GetPrimAtPath(ROOT + "/Stations")
        return list(group.GetChildren()) if group else []

    # ------------------------------------------------------------ UI
    def _build(self):
        root = self._root()
        self._rows, self._status = [], {}
        with ui.VStack(spacing=4, style={"margin": 2}):
            if root is None:
                ui.Label("No /World/TrafficData in this stage.\nBuild the city with city/build_city.py.", height=40)
                return
            ui.Label(f"{self._get(root, 'data:provider', '')}\n{self._get(root, 'data:license', '')}",
                     height=34, style={"color": GREY})
            with ui.HStack(height=22):
                ui.Label("Data source (next Play)", width=190,
                         tooltip="replay: recorded file, live: the open-data feed, off: closed network. Applies at the next Play")
                mode = str(self._get(root, "data:mode", "off"))
                combo = ui.ComboBox(MODES.index(mode) if mode in MODES else 2, *MODES)
                combo.model.get_item_value_model().add_value_changed_fn(
                    lambda m: self._set("data:mode", MODES[m.as_int]))
            with ui.HStack(height=22):
                ui.Label("Flow scale (live)", width=190,
                         tooltip="simulated cars per measured passenger-car unit. Applies while playing")
                scale = ui.FloatDrag(min=0.02, max=0.6, step=0.01)
                scale.model.set_value(float(self._get(root, "data:flowScale", 0.12)))
                scale.model.add_value_changed_fn(lambda m: self._set("data:flowScale", float(m.as_float)))
            with ui.HStack(height=22):
                ui.Label("Replay s per frame (next Play)", width=190,
                         tooltip="simulated seconds per recorded data frame. Applies at the next Play")
                fs = ui.FloatDrag(min=5.0, max=120.0, step=1.0)
                fs.model.set_value(float(self._get(root, "data:frameSeconds", 20.0)))
                fs.model.add_value_changed_fn(lambda m: self._set("data:frameSeconds", float(m.as_float)))
            with ui.HStack(height=22):
                ui.Label("Show detectors and speed strips", width=230)
                box = ui.CheckBox(width=20)
                box.model.set_value(bool(self._get(root, "data:overlay", True)))
                box.model.add_value_changed_fn(lambda m: self._overlay(m.as_bool))
            ui.Separator(height=6)
            for key, title in (("time", "Data time"), ("cars", "Cars on the road"), ("flow", "Entered / left / turned away"),
                               ("geh", "Segments with GEH < 5"), ("links", "Detector links reporting")):
                with ui.HStack(height=18):
                    ui.Label(title, width=190)
                    self._status[key] = ui.Label("-")
            ui.Separator(height=6)
            with ui.HStack(height=18):
                for title, width in COLS:
                    ui.Label(title, width=width, style={"color": GREY})
            stations = self._stations(root)
            with ui.ScrollingFrame():
                with ui.VStack(spacing=1):
                    for prim in stations:
                        with ui.HStack(height=17):
                            e = self._get(prim, "vd:edge")
                            d = (e[2] - e[0], e[3] - e[1]) if e is not None else None
                            ui.Label(str(self._get(prim, "vd:roadEn", "") or self._get(prim, "vd:id", "")), width=COLS[0][1])
                            ui.Label(ARROW.get(d, "?"), width=COLS[1][1])
                            cells = [ui.Label("-", width=w) for _, w in COLS[2:]]
                            edge = prim.GetStage().GetPrimAtPath(f"{ROOT}/Edges/e_{e[0]}_{e[1]}_{e[2]}_{e[3]}") if e is not None else None
                            self._rows.append((prim, edge, cells))
        self._key = (id(root.GetStage()), len(stations))

    def _overlay(self, on):
        self._set("data:overlay", bool(on))
        root = self._root()
        if root:
            img = UsdGeom.Imageable(root)
            img.MakeVisible() if on else img.MakeInvisible()

    # ------------------------------------------------------------ refresh
    def _on_update(self, _event):
        self._tick += 1
        if self._tick % 30 or not self._window or not self._window.visible:
            return
        root = self._root()
        key = (id(root.GetStage()), len(self._stations(root))) if root else None
        if key != self._key:   # another stage was opened or built
            self._key = key
            self._window.frame.rebuild()
            return
        if root is None or not self._status:
            return
        try:
            self._refresh(root)
        except Exception:      # prims can disappear while a stage is closing
            self._key = None

    def _refresh(self, root):
        g = lambda name, default=0: self._get(root, name, default)
        ok = 0
        for prim, edge, cells in self._rows:
            good = bool(self._get(prim, "vd:ok", False))
            ok += good
            speed = float(self._get(prim, "vd:speedKmh", -1.0))
            occ = float(self._get(prim, "vd:occupancyPct", -1.0))
            cells[0].text = f"{float(self._get(prim, 'vd:pcuPerMin', 0.0)):.1f}" if good else "no data"
            cells[1].text = f"{speed:.0f}" if good and speed >= 0 else "-"
            cells[1].style = {"color": GREY if not good or speed < 0 else GREEN if speed >= 40 else AMBER if speed >= 25 else RED}
            cells[2].text = f"{occ:.0f}" if good and occ >= 0 else "-"
            cells[3].text = f"{float(self._get(edge, 'flow:simVehPerMin', 0.0)):.1f}" if edge else "-"
        when = str(g("data:time", ""))
        self._status["time"].text = ("off: closed network of 80 cars" if when == "off"
                                     else when[:16].replace("T", " ") if when else "waiting for data (press Play)")
        self._status["cars"].text = str(g("sim:activeCars"))
        self._status["flow"].text = f"{g('sim:entered')} / {g('sim:exited')} / {g('sim:unserved')}"
        geh = float(g("sim:gehPctUnder5", -1.0))
        self._status["geh"].text = f"{geh:.0f} %" if geh >= 0 else "after 6 min of simulation"
        self._status["links"].text = f"{ok} of {len(self._rows)}"
