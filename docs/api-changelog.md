# The Lumascope API changelog

Every change to the API since it froze, at plugin API level 330
([`plugin-api-levels.md`](plugin-api-levels.md)), is a row here, with the
level it raised and the first version that carries it. Before the freeze the API changed
freely, and nothing from then is recorded here. What the API is, and
what freezes, is the guide's ([`api-guide.md`](api-guide.md)).

- **Type** `additive` (a new optional argument, field or member): a minor
  version bump (4.x.0); a patch bump is fixes only.
- **Type** `behavior-change`: a minor version bump.
- **Type** `rename` / `removal`: a deprecation cycle (the old name kept with a
  `FutureWarning`, removed in the next major version), or a major version bump.

| Level | Version | Type | Member | Change |
|---|---|---|---|---|
| 331 | 4.0.0 | additive | `Notification.heading`, `Notification.interrupts` | Fields on the wire: the `outcome` event carries both, as Python reads them, so a REST client no longer composes them from `notice_level`, `title`, `kind` and `remedy`. |
| 332 | 4.0.0 | additive | `PostProcessingAPI.with_pixels_per_um` | New: a cell-count method at a typed pixels-per-um, by the rule the windows' Pixel Ratio box uses (the words typed for a number; empty or None for each image's own scale), in-process and over REST. |
| 333 | 4.0.0 | additive | `RunFiles.run_dir` | New field: the run's folder, as `files_written` names it (None for a run that saved nothing), so a caller holding only the files job finds the run's images. |
| 334 | 4.0.0 | additive | `ScopeSession.set_engineering_mode`, `set_setting`, `assign_turret_objective`, `set_scale_bar_enabled`; `CameraAPI.set_auto_exposure`, `set_high_conversion_gain`, `set_line_noise_reduction`, `set_image_mode` | Each returns its read after the write (`engineering_mode`, `setting(path)`, `turret_objective(slot)`, ...), where it returned None, so a Python caller is told what a `PUT` over REST answers. |
| 335 | 4.0.0 | additive | `WorkItem.text` | New: the work in words a person reads, its name then its seconds, percent or count left, as LumaViewPro's status line and its close show it; the `status` event's `live_work` items carry it, so a REST client no longer composes it from `name`, `elapsed_s`, `total_s`, `progress_pct` and `left`. |
| 336 | 4.0.0 | additive | `ScopeSession.folder_to_open` | New: the folder to show a person asking to see their saves, the last save's (`last_save_folder`), else the live folder, absolute, so a window no longer joins the two itself. |
| 337 | 4.0.0 | additive | `RuntimeState.target_well`, `TargetWell`, `PlateWell`, `NoWell`, `NoWellReason` | New: the well under where X and Y are going on a plate, its column, row and label, or `NoWell` with why there is none (`no_stage`, `target_unknown`, `no_wells`, `off_plate`), so a window drawing a plate map no longer converts the target and looks the well up itself. |
| 338 | 4.0.0 | additive | `RunProgress.files_left`, `RunProgress.files_stuck_write` | New: the run's own writes not yet on disk, from its start until the last lands (then None), and the stuck write it waits on, named as `WorkItem.stuck_write` names it, so a window shows a finished run's drain on that run without joining the live work to `is_last_run`. |
| 339 | 4.0.0 | additive | `TurretSlotQuestion.message` | New: the question in words a person reads, its steps numbered from 1, why it is asked and the question itself, as LumaViewPro's Turret Slot box shows it; `GET /api/v1/turret_slot_questions` carries it, so a REST client no longer composes it from `step_indexes`, `reassigned_step_indexes` and `choices`. |
| 340 | 4.0.0 | behavior-change | `PostProcessingAPI.video`, `Video.frame_rate_fps` | A playback rate given as blank text (`''`, or only spaces) is no rate, the recording played at its own rate as None plays it, where it was refused `invalid_setting` in words that offered nothing as the recording's own rate; a window passes its box's text as typed. |
| 341 | 4.0.0 | behavior-change | reason `stage_stopped` (`RunEndReason.STAGE_STOPPED`) | A run ended by STOP says "The run was stopped.", where it said "The stage was told to stop, so the run ended.", wrong whenever nothing was moving (a protocol's wait between scans); the reason's meaning says a STOP was sent, the status `aborted`, the reason and the title `Stopped` unchanged. |
| 342 | 4.0.0 | behavior-change | `MotionAPI.stop_motion` | A STOP press on a scope with no motors (a manual model) is taken, its press listeners told so a run or a recording ends, and returns, where it was refused `axis_absent` after ending them, so every STOP during a run there was told as a refusal; `not_connected` (a motor controller out of reach) still refuses it, and `MotionAPI.halt` keeps `axis_absent`. |
| 343 | 4.0.0 | additive | `ScopeInUseError.held_by`, `HoldingProcess` | New: the other program holding the scope, its process id and command line, named in the refusal's words too, when one is found (None for this process's other real scope); LumaViewPro's window and the REST server name it the same way when a second start is refused, so a person no longer finds it with `ps` or Task Manager to close it. |
