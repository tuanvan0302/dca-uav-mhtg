"""Demo app: run DCA, WM and DCA + WM on one scene, replay them side by side in 3D and
export comparison videos.

  python -m demoapp                      # random scene, type Mixed, difficulty Medium
  python -m demoapp --type tunnel --level fast --model v2
  python -m demoapp --scene data/scenes/hard_test/tunnel_patrol_base_0001012.json
  python -m demoapp --family tunnel_patrol --seed 1000042

Layout of the package
  config   methods shown, sensors, world-model choices, frozen planner options, colours
  scenes   default scene pool and scene titles
  runner   runs the methods in parallel worker processes (uavnav.sim.run_episode, log=True)
  trace    RunResult: one logged episode with time interpolation helpers
  scene3d  the 3D scene of one view (PyVista), shared by the app and the video export
  strip    clearance-over-time strip that doubles as the timeline scrubber
  export   off-screen MP4 export
  window   the main window
"""
