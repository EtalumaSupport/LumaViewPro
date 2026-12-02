# LumaViewPro API reference

<!-- Generated from the code; do not edit. Regenerate: LVP_WRITE_API_REFERENCE=1 python3 -m pytest tests/guards/test_the_api_is_declared.py -k reference -->

Every member and field of the API, rendered from the source: a member is API when it carries `@api` and is not marked `engineering` (a bench or support member, which this reference leaves out), a field when its class names it in `@api_fields`. Anything else is not API, whatever its name, and can change in any release. A member marked *in-process* is API for a caller in the same process (Python, MATLAB calling Python) and is kept off the wire. How the API fits together, and how to use it, is the guide: [`api-guide.md`](api-guide.md), and the files its map names under `guide/`.

Every name with a section of its own is imported from `lumascope`, as its heading says: `from lumascope import ScopeSession`.

Every entry has an anchor: `<a id="ScopeSession">` for a class, a function or an outcome, `<a id="ScopeSession.create">` for a member or a field. Read the one entry a task needs by its anchor, not the whole file; a class's section opens with a table of its members.

A member's **Raises** is its contract: each outcome class it raises, with the reasons it quotes; a member that raises nothing says so beside its marks. **Outcomes** lists those with the outcomes of the doors the member enters (a hardware lane, a guarded write, a post-processing build's admission), refusals and faults alike; for a member on the wire they are **Outcomes by REST status**, under the HTTP status each answers, which leaves out what no route can meet (a `BlockingCallRefusedError`: a REST call runs its member on a thread of its own). A request can also be refused by the server before its member runs, a [`ServerRefusedError`](#ServerRefusedError): `invalid_request` (422), arguments that do not fit the member, a NaN or an infinity among them, and the reasons under its entry; no route lists those. Every outcome class, with each reason's cause and status, is under [Outcomes](#outcomes).

A member's doors are named beside its marks (`enters:`):

- `lane_call`: made on a hardware lane and waited for; refused while another activity holds the scope or another client holds the control session, and after the scope's shutdown.
- `lane_override`: made on a hardware lane and waited for, whatever holds the scope; refused only after the scope's shutdown.
- `lane_submit`: put on a hardware lane without waiting; refused as `lane_call` is.
- `guarded_write`: a setting or a file written; refused while another client holds the control session, or once the session is closing.
- `post_processing`: a build on the post-processing lane; refused while the scope's work needs the host, or with no room to write.

A name in a signature with no section of its own is a type alias: it stands for the type beside it, and `lumascope` does not export it.

- <a id="BoardConfigValue"></a>`BoardConfigValue`: `str | int | float | bool | list | dict | None`
- <a id="FilePath"></a>`FilePath`: `str | PathLike[str]`
- <a id="ProgressCallback"></a>`ProgressCallback`: `Callable[[float, str | None], None]`
- <a id="SettingValue"></a>`SettingValue`: `str | int | float | bool | list | dict | None`

<a id="to_dict"></a>A **record** crosses the wire as its data, unless its entry says it is in-process only. A field shown with `= value` takes that value when it is left out, by a Python maker and in a wire body alike, and one shown with `= ...` a value the record makes as it is built, as its description says; every other field is required. In the same process every record also answers `to_dict()`, *in-process*, for a caller that takes a dict and not a record, such as MATLAB's `struct()`:

This record's fields as a dict of plain Python data: a nested record a dict, an enum its string, a sequence a list.

A path, a handle and a running call stay the live objects they are, a
NaN stays a NaN, and a key keeps its type.

**Raises**

- `NoWireFormError`: a field holds a `timedelta`, or a record that publishes no field; neither has a plain form.

## Contents

**Classes**

- [`ScopeSession`](#ScopeSession)
- [`ManualCaptureController`](#ManualCaptureController)
- [`ManualRecordingController`](#ManualRecordingController)
- [`PostProcessingAPI`](#PostProcessingAPI)
- [`Lumascope`](#Lumascope)
- [`CameraAPI`](#CameraAPI)
- [`DiagnosticsAPI`](#DiagnosticsAPI)
- [`IlluminationAPI`](#IlluminationAPI)
- [`ImagingAPI`](#ImagingAPI)
- [`MotionAPI`](#MotionAPI)
- [`RuntimeState`](#RuntimeState)
- [`SimulationAPI`](#SimulationAPI)
- [`HeldClaim`](#HeldClaim)
- [`LiveProcessingRegistry`](#LiveProcessingRegistry)
- [`Operation`](#Operation)
- [`PluginRegistry`](#PluginRegistry)
- [`PostProcessingRegistry`](#PostProcessingRegistry)
- [`Protocol`](#Protocol)
- [`ProtocolRunner`](#ProtocolRunner)
- [`Server`](#Server)
- [`UIRegistry`](#UIRegistry)

**Functions**

- [`build_app`](#build_app)
- [`build_server`](#build_server)
- [`configure_logging`](#configure_logging)
- [`outcome_of`](#outcome_of)

**Records**

- [`AppliedAutoGain`](#AppliedAutoGain)
- [`AppliedExposure`](#AppliedExposure)
- [`AppliedGain`](#AppliedGain)
- [`AutoGainLock`](#AutoGainLock)
- [`AutoGainSettings`](#AutoGainSettings)
- [`AxisLimits`](#AxisLimits)
- [`AxisPosition`](#AxisPosition)
- [`BringUpRecord`](#BringUpRecord)
- [`BuildResult`](#BuildResult)
- [`BuildStep`](#BuildStep)
- [`BuildsResult`](#BuildsResult)
- [`CameraLimits`](#CameraLimits)
- [`CameraLink`](#CameraLink)
- [`CameraSettingLimits`](#CameraSettingLimits)
- [`CameraSettingsInEffect`](#CameraSettingsInEffect)
- [`CaptureTally`](#CaptureTally)
- [`CapturedStill`](#CapturedStill)
- [`CellCountFilters`](#CellCountFilters)
- [`CellCountImage`](#CellCountImage)
- [`CellCountMethod`](#CellCountMethod)
- [`CellCountPreview`](#CellCountPreview)
- [`CellCountResult`](#CellCountResult)
- [`CellCountSizeScale`](#CellCountSizeScale)
- [`CellCounts`](#CellCounts)
- [`Change`](#Change)
- [`ChannelIdentity`](#ChannelIdentity)
- [`ChannelRecord`](#ChannelRecord)
- [`ChannelSettings`](#ChannelSettings)
- [`ChannelSliderMaxima`](#ChannelSliderMaxima)
- [`ClockMapping`](#ClockMapping)
- [`ControlSession`](#ControlSession)
- [`ControlsLock`](#ControlsLock)
- [`Credit`](#Credit)
- [`DegradedOutput`](#DegradedOutput)
- [`DeliveredRate`](#DeliveredRate)
- [`DisconnectFailure`](#DisconnectFailure)
- [`DrawingGpu`](#DrawingGpu)
- [`EnhanceResult`](#EnhanceResult)
- [`EnhancedFile`](#EnhancedFile)
- [`ExcludedInput`](#ExcludedInput)
- [`FailedCapture`](#FailedCapture)
- [`FieldOfView`](#FieldOfView)
- [`FilesWritten`](#FilesWritten)
- [`FilterBounds`](#FilterBounds)
- [`FocusFailure`](#FocusFailure)
- [`Frame`](#Frame)
- [`FrameCaptured`](#FrameCaptured)
- [`FrameDelivered`](#FrameDelivered)
- [`FrameRecord`](#FrameRecord)
- [`FrameRule`](#FrameRule)
- [`FrameSize`](#FrameSize)
- [`FrameTime`](#FrameTime)
- [`GpuAdapter`](#GpuAdapter)
- [`GraphOptions`](#GraphOptions)
- [`GraphResult`](#GraphResult)
- [`HostReading`](#HostReading)
- [`ImageStatistics`](#ImageStatistics)
- [`InjectedFault`](#InjectedFault)
- [`Judgment`](#Judgment)
- [`Labware`](#Labware)
- [`LedBoardInfo`](#LedBoardInfo)
- [`LedReading`](#LedReading)
- [`LeftOutImage`](#LeftOutImage)
- [`LiveFolderEntry`](#LiveFolderEntry)
- [`LiveWork`](#LiveWork)
- [`MissingPart`](#MissingPart)
- [`MotorBoardInfo`](#MotorBoardInfo)
- [`NamespaceHealth`](#NamespaceHealth)
- [`Notification`](#Notification)
- [`Objective`](#Objective)
- [`ObjectiveQuestion`](#ObjectiveQuestion)
- [`OpticsStatus`](#OpticsStatus)
- [`Outcome`](#Outcome)
- [`PartStatus`](#PartStatus)
- [`PlateLocation`](#PlateLocation)
- [`PluginHealth`](#PluginHealth)
- [`PluginNotLoaded`](#PluginNotLoaded)
- [`PluginRuntimeFailure`](#PluginRuntimeFailure)
- [`PluginSpec`](#PluginSpec)
- [`PluginStatus`](#PluginStatus)
- [`PositionChanged`](#PositionChanged)
- [`ProcessorResult`](#ProcessorResult)
- [`ProgramCpu`](#ProgramCpu)
- [`ProtocolSizeAdvisory`](#ProtocolSizeAdvisory)
- [`Reach`](#Reach)
- [`RecordingFinished`](#RecordingFinished)
- [`Remedy`](#Remedy)
- [`RunEnded`](#RunEnded)
- [`RunEvents`](#RunEvents)
- [`RunFiles`](#RunFiles)
- [`RunOutcome`](#RunOutcome)
- [`RunProgress`](#RunProgress)
- [`SavedStill`](#SavedStill)
- [`ScanEnded`](#ScanEnded)
- [`ScanStarted`](#ScanStarted)
- [`ScopeCapabilities`](#ScopeCapabilities)
- [`ScopeModel`](#ScopeModel)
- [`SensorExposure`](#SensorExposure)
- [`SettingsChanged`](#SettingsChanged)
- [`SettingsSetAside`](#SettingsSetAside)
- [`ShownChannel`](#ShownChannel)
- [`SimulatedCameraReadRefusal`](#SimulatedCameraReadRefusal)
- [`SimulatedCameraWriteRefusal`](#SimulatedCameraWriteRefusal)
- [`SimulatedModelAnswer`](#SimulatedModelAnswer)
- [`SimulatedScope`](#SimulatedScope)
- [`SimulatedStall`](#SimulatedStall)
- [`SimulatedUsbBinding`](#SimulatedUsbBinding)
- [`SizeSliderStops`](#SizeSliderStops)
- [`SkippedBuild`](#SkippedBuild)
- [`SlowCameraStop`](#SlowCameraStop)
- [`StageDistance`](#StageDistance)
- [`StageOffset`](#StageOffset)
- [`StagePosition`](#StagePosition)
- [`Status`](#Status)
- [`StepFrames`](#StepFrames)
- [`StepRecord`](#StepRecord)
- [`StepStarted`](#StepStarted)
- [`Stitch`](#Stitch)
- [`Substitution`](#Substitution)
- [`SumProgress`](#SumProgress)
- [`SupportReportSaved`](#SupportReportSaved)
- [`TilingConfig`](#TilingConfig)
- [`TurretChanged`](#TurretChanged)
- [`TurretSlotQuestion`](#TurretSlotQuestion)
- [`TurretStatus`](#TurretStatus)
- [`UiDispatcher`](#UiDispatcher)
- [`UnfitArgument`](#UnfitArgument)
- [`UsbBoundDriver`](#UsbBoundDriver)
- [`UsbBusCensus`](#UsbBusCensus)
- [`UsbCensusDevice`](#UsbCensusDevice)
- [`UsbDeviceBinding`](#UsbDeviceBinding)
- [`UsbIdentityBindings`](#UsbIdentityBindings)
- [`Video`](#Video)
- [`VideoConfig`](#VideoConfig)
- [`VideoProgress`](#VideoProgress)
- [`WorkItem`](#WorkItem)
- [`ZProject`](#ZProject)

**[Closed sets](#closed-sets)**

- [`AcquireMode`](#AcquireMode)
- [`AutoGainConvergence`](#AutoGainConvergence)
- [`AutoGainProfile`](#AutoGainProfile)
- [`Axis`](#Axis)
- [`AxisState`](#AxisState)
- [`Background`](#Background)
- [`Board`](#Board)
- [`Caller`](#Caller)
- [`CameraAutoMode`](#CameraAutoMode)
- [`CameraReadAnswer`](#CameraReadAnswer)
- [`CameraReadNode`](#CameraReadNode)
- [`CameraShutter`](#CameraShutter)
- [`CameraWriteAnswer`](#CameraWriteAnswer)
- [`CameraWriteNode`](#CameraWriteNode)
- [`Counter`](#Counter)
- [`DisconnectStep`](#DisconnectStep)
- [`EntryKind`](#EntryKind)
- [`FilesOutcome`](#FilesOutcome)
- [`FrameChunk`](#FrameChunk)
- [`FrameValiditySource`](#FrameValiditySource)
- [`GpuHybridType`](#GpuHybridType)
- [`Holder`](#Holder)
- [`HomeFault`](#HomeFault)
- [`HomeTarget`](#HomeTarget)
- [`IdentitySource`](#IdentitySource)
- [`ImageMode`](#ImageMode)
- [`Interlock`](#Interlock)
- [`LedCommandSet`](#LedCommandSet)
- [`LedState`](#LedState)
- [`LeftOutReason`](#LeftOutReason)
- [`LightTiming`](#LightTiming)
- [`MergeReason`](#MergeReason)
- [`Modality`](#Modality)
- [`MotorCommandSet`](#MotorCommandSet)
- [`OutcomeKind`](#OutcomeKind)
- [`OutputFormat`](#OutputFormat)
- [`Part`](#Part)
- [`PartReason`](#PartReason)
- [`PostProcessingOperation`](#PostProcessingOperation)
- [`RecordingEndReason`](#RecordingEndReason)
- [`RefusalCause`](#RefusalCause)
- [`RemedyName`](#RemedyName)
- [`RunEndReason`](#RunEndReason)
- [`RunStatus`](#RunStatus)
- [`SessionLifecycle`](#SessionLifecycle)
- [`SettingSource`](#SettingSource)
- [`SimulatorTier`](#SimulatorTier)
- [`Slide`](#Slide)
- [`StageAxis`](#StageAxis)
- [`StitchAlgorithm`](#StitchAlgorithm)
- [`StitchMode`](#StitchMode)
- [`SupportReportKind`](#SupportReportKind)
- [`TimestampSource`](#TimestampSource)
- [`Trendline`](#Trendline)
- [`UIMountPoint`](#UIMountPoint)
- [`VideoPhase`](#VideoPhase)
- [`WorkKind`](#WorkKind)
- [`ZProjectMethod`](#ZProjectMethod)

**[Outcomes](#outcomes)**

- [`LumascopeError`](#LumascopeError)
- [`AlreadyStartedError`](#AlreadyStartedError)
- [`ArgumentRefusedError`](#ArgumentRefusedError)
- [`ArgumentTypeRefusedError`](#ArgumentTypeRefusedError)
- [`AutoGainNotSettledError`](#AutoGainNotSettledError)
- [`AutofocusAborted`](#AutofocusAborted)
- [`AutofocusFailedError`](#AutofocusFailedError)
- [`AutofocusLedsHeldError`](#AutofocusLedsHeldError)
- [`AutofocusOutOfTravelError`](#AutofocusOutOfTravelError)
- [`AutofocusRunEnded`](#AutofocusRunEnded)
- [`AutofocusStopped`](#AutofocusStopped)
- [`AutofocusZNotRestoredError`](#AutofocusZNotRestoredError)
- [`AxisMovingError`](#AxisMovingError)
- [`AxisStateUnknownError`](#AxisStateUnknownError)
- [`BinningSubstitutedNotice`](#BinningSubstitutedNotice)
- [`BlockingCallRefusedError`](#BlockingCallRefusedError)
- [`BoardNoReplyError`](#BoardNoReplyError)
- [`BoardPortFailedError`](#BoardPortFailedError)
- [`BoardReplyUnreadableError`](#BoardReplyUnreadableError)
- [`BoardReportedError`](#BoardReportedError)
- [`BringUpError`](#BringUpError)
- [`CameraConfigNotAppliedNotice`](#CameraConfigNotAppliedNotice)
- [`CameraDriverRepairFailedError`](#CameraDriverRepairFailedError)
- [`CameraDriverRepairRefusedError`](#CameraDriverRepairRefusedError)
- [`CameraDriverRepairedNotice`](#CameraDriverRepairedNotice)
- [`CameraFeatureAbsentNotice`](#CameraFeatureAbsentNotice)
- [`CameraFirmwareMissingError`](#CameraFirmwareMissingError)
- [`CameraNoAnswerError`](#CameraNoAnswerError)
- [`CameraNodeNotReadableError`](#CameraNodeNotReadableError)
- [`CameraNotAvailableError`](#CameraNotAvailableError)
- [`CameraReadFailedError`](#CameraReadFailedError)
- [`CameraSettingRejected`](#CameraSettingRejected)
- [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError)
- [`CameraSetupFailedError`](#CameraSetupFailedError)
- [`CameraStopStalledNotice`](#CameraStopStalledNotice)
- [`CameraStreamStalledError`](#CameraStreamStalledError)
- [`CameraStreamStartFailedError`](#CameraStreamStartFailedError)
- [`CameraUsbDriverUnusableError`](#CameraUsbDriverUnusableError)
- [`CameraUsbLookupFailedError`](#CameraUsbLookupFailedError)
- [`CameraUsbNotFoundError`](#CameraUsbNotFoundError)
- [`CameraUsbOpenFailedError`](#CameraUsbOpenFailedError)
- [`CameraWriteFailedError`](#CameraWriteFailedError)
- [`CaptureError`](#CaptureError)
- [`CaptureFailedError`](#CaptureFailedError)
- [`CaptureLocationError`](#CaptureLocationError)
- [`CapturePositionNotRecordedNotice`](#CapturePositionNotRecordedNotice)
- [`CatalogNameRefusedError`](#CatalogNameRefusedError)
- [`CellCountScaleDroppedNotice`](#CellCountScaleDroppedNotice)
- [`ChannelBlockSupersededNotice`](#ChannelBlockSupersededNotice)
- [`ChannelBlockUnusableNotice`](#ChannelBlockUnusableNotice)
- [`ChannelRowsSkippedNotice`](#ChannelRowsSkippedNotice)
- [`ChannelSettingCappedNotice`](#ChannelSettingCappedNotice)
- [`ClaimStillLentError`](#ClaimStillLentError)
- [`CompositeFailedError`](#CompositeFailedError)
- [`ConfigError`](#ConfigError)
- [`ConfigReadError`](#ConfigReadError)
- [`ConfigurationDefectError`](#ConfigurationDefectError)
- [`ControlSessionRefusedError`](#ControlSessionRefusedError)
- [`DiagnosticRefusedError`](#DiagnosticRefusedError)
- [`DriverNotLiveError`](#DriverNotLiveError)
- [`DuplicateCaptureFilenamesNotice`](#DuplicateCaptureFilenamesNotice)
- [`ExposureAtMaximumNotice`](#ExposureAtMaximumNotice)
- [`ExposureAtMinimumNotice`](#ExposureAtMinimumNotice)
- [`FalsifyingChangeInFlightError`](#FalsifyingChangeInFlightError)
- [`Fault`](#Fault)
- [`FileWriterNotStuckError`](#FileWriterNotStuckError)
- [`FileWriterReplacedError`](#FileWriterReplacedError)
- [`FileWriterStalledError`](#FileWriterStalledError)
- [`FocusKeptNotice`](#FocusKeptNotice)
- [`FocusNotSavedError`](#FocusNotSavedError)
- [`FocusNotWrittenError`](#FocusNotWrittenError)
- [`FrameDepthError`](#FrameDepthError)
- [`FrameHandlerRemovedError`](#FrameHandlerRemovedError)
- [`FrameRefittedNotice`](#FrameRefittedNotice)
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError)
- [`HardwareError`](#HardwareError)
- [`HoldEndedError`](#HoldEndedError)
- [`HomingFailedError`](#HomingFailedError)
- [`HomingFaultError`](#HomingFaultError)
- [`HomingStoppedError`](#HomingStoppedError)
- [`HyperstackNotBuiltError`](#HyperstackNotBuiltError)
- [`HyperstacksSavedNotice`](#HyperstacksSavedNotice)
- [`HyperstacksSavingNotice`](#HyperstacksSavingNotice)
- [`ImageSaveError`](#ImageSaveError)
- [`InputFramesUnusableError`](#InputFramesUnusableError)
- [`InstallationFileError`](#InstallationFileError)
- [`KeepAwakeNotHeldNotice`](#KeepAwakeNotHeldNotice)
- [`LaneCallStillRunningError`](#LaneCallStillRunningError)
- [`LedBoardUnavailableError`](#LedBoardUnavailableError)
- [`LedFirmwareWedgedError`](#LedFirmwareWedgedError)
- [`LedSafetyOffNotTakenError`](#LedSafetyOffNotTakenError)
- [`LiveFolderFileNotWrittenError`](#LiveFolderFileNotWrittenError)
- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError)
- [`LoggingConfigurationRefusedError`](#LoggingConfigurationRefusedError)
- [`LowSystemResourcesNotice`](#LowSystemResourcesNotice)
- [`MotionInterlockError`](#MotionInterlockError)
- [`MotionNotCompletedError`](#MotionNotCompletedError)
- [`MotorBoardUnavailableError`](#MotorBoardUnavailableError)
- [`MotorStopFailedError`](#MotorStopFailedError)
- [`MoveFaultError`](#MoveFaultError)
- [`MoveNotCompletedError`](#MoveNotCompletedError)
- [`MoveStoppedError`](#MoveStoppedError)
- [`MoveWaitExpiredError`](#MoveWaitExpiredError)
- [`NoHardwareDetectedNotice`](#NoHardwareDetectedNotice)
- [`NoWireFormError`](#NoWireFormError)
- [`Notice`](#Notice)
- [`ObjectiveUnknownError`](#ObjectiveUnknownError)
- [`OperationSettleRefusedError`](#OperationSettleRefusedError)
- [`OperationWaitExpiredError`](#OperationWaitExpiredError)
- [`PackagesNotAsPinnedError`](#PackagesNotAsPinnedError)
- [`PixelSizeUnknownError`](#PixelSizeUnknownError)
- [`PluginError`](#PluginError)
- [`PluginFailedError`](#PluginFailedError)
- [`PluginNotLoadedError`](#PluginNotLoadedError)
- [`PluginProcessorSkippedError`](#PluginProcessorSkippedError)
- [`PluginRegistrationError`](#PluginRegistrationError)
- [`PositionOutOfRangeError`](#PositionOutOfRangeError)
- [`PostProcessingFailedError`](#PostProcessingFailedError)
- [`PostProcessingRefusedError`](#PostProcessingRefusedError)
- [`ProtocolAsksForStimulationError`](#ProtocolAsksForStimulationError)
- [`ProtocolError`](#ProtocolError)
- [`ProtocolFormatError`](#ProtocolFormatError)
- [`ProtocolNotLoadedError`](#ProtocolNotLoadedError)
- [`ProtocolNotSavedError`](#ProtocolNotSavedError)
- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError)
- [`ProtocolScheduleRefusedError`](#ProtocolScheduleRefusedError)
- [`ProtocolStepsInvalidNotice`](#ProtocolStepsInvalidNotice)
- [`Quiet`](#Quiet)
- [`RecordIncompleteError`](#RecordIncompleteError)
- [`RecordingDetailsNotSavedError`](#RecordingDetailsNotSavedError)
- [`RecordingFinalizeError`](#RecordingFinalizeError)
- [`RecordingFramesUnstampedError`](#RecordingFramesUnstampedError)
- [`RecordingPositionNotRecordedNotice`](#RecordingPositionNotRecordedNotice)
- [`RecordingRefusedError`](#RecordingRefusedError)
- [`RecordingSavedLateNotice`](#RecordingSavedLateNotice)
- [`RecordingStoppedError`](#RecordingStoppedError)
- [`Refusal`](#Refusal)
- [`RestServerNotStartedError`](#RestServerNotStartedError)
- [`RunCheckFailedError`](#RunCheckFailedError)
- [`RunCleanupFailedError`](#RunCleanupFailedError)
- [`RunEndedByStopNotice`](#RunEndedByStopNotice)
- [`RunFailedError`](#RunFailedError)
- [`RunFailedToStartError`](#RunFailedToStartError)
- [`RunFilesNotWrittenError`](#RunFilesNotWrittenError)
- [`RunImagesNotSavedError`](#RunImagesNotSavedError)
- [`RunIncompleteError`](#RunIncompleteError)
- [`RunWaitExpiredError`](#RunWaitExpiredError)
- [`RunWriteRefusedError`](#RunWriteRefusedError)
- [`ScopeDisconnectError`](#ScopeDisconnectError)
- [`ScopeInUseError`](#ScopeInUseError)
- [`ScopeModelDeferredNotice`](#ScopeModelDeferredNotice)
- [`ServerRefusedError`](#ServerRefusedError)
- [`SessionClosingError`](#SessionClosingError)
- [`SettingRefusedError`](#SettingRefusedError)
- [`SettingsFileError`](#SettingsFileError)
- [`SettingsFileNotReplacedError`](#SettingsFileNotReplacedError)
- [`SettingsFileNotWrittenError`](#SettingsFileNotWrittenError)
- [`SettingsNotSavedNotice`](#SettingsNotSavedNotice)
- [`SimulatorTierFallbackNotice`](#SimulatorTierFallbackNotice)
- [`SingleScanNotice`](#SingleScanNotice)
- [`SlowFileWritesNotice`](#SlowFileWritesNotice)
- [`StepEditRefusedError`](#StepEditRefusedError)
- [`StepNotFoundError`](#StepNotFoundError)
- [`StoredSettingReplacedNotice`](#StoredSettingReplacedNotice)
- [`SupportReportNotSavedError`](#SupportReportNotSavedError)
- [`ValueClampedNotice`](#ValueClampedNotice)
- [`VideoFramesDroppedError`](#VideoFramesDroppedError)
- [`VideoNotFinishedError`](#VideoNotFinishedError)
- [`VideoWriterFailedError`](#VideoWriterFailedError)

**Tables**

- [Routes](#routes)
- [Events](#events)
- [Saved-file facts](#saved-file-facts)
- [Settings](#settings)

<a id="ScopeSession"></a>
## `lumascope.ScopeSession`

Made by [`ScopeSession.create`](#ScopeSession.create); every member below is on the wire under `/api/v1/` unless it is in-process.  
Taken by: [`build_app`](#build_app), [`build_server`](#build_server).

One microscope session: `create` brings the scope up, `shutdown` ends it.

Session things are its members; hardware is `scope`
(`session.scope.<api>`).

| Member | Summary |
|---|---|
| [`acting_in_control`](#ScopeSession.acting_in_control) | Act in the control session named by its id for the length of a `with` block. |
| [`add_outcome_listener`](#ScopeSession.add_outcome_listener) | Hear every outcome the scope reports from now on. |
| [`add_settings_listener`](#ScopeSession.add_settings_listener) | Call `listener(paths)` after each write that stores settings. |
| [`add_shown_channel_listener`](#ScopeSession.add_shown_channel_listener) | Tell `listener` `(channel, lit)` each time the shown channel moves, or the session lights or darkens it. |
| [`add_status_listener`](#ScopeSession.add_status_listener) | Call `listener()` once now and again at each change of `status`'s run state. |
| [`add_step`](#ScopeSession.add_step) | Add a step to `protocol` from this session's settings and live position. |
| [`app_version`](#ScopeSession.app_version) | The application's version, `4.0.0-beta36`; None where the build has none. |
| [`apply_focus_to_channel_steps`](#ScopeSession.apply_focus_to_channel_steps) | Save the live Z as `channel`'s focus and as the Z of its every step. |
| [`apply_remedy`](#ScopeSession.apply_remedy) | Take the action an outcome named as its remedy, and return its answer. |
| [`apply_tiling`](#ScopeSession.apply_tiling) | Expand each step of `protocol` not yet tiled into the tile grid `tiling`. |
| [`apply_zstacking`](#ScopeSession.apply_zstacking) | Expand every step of `protocol` not already in a stack into the stored z-stack. |
| [`assign_turret_objective`](#ScopeSession.assign_turret_objective) | Bind `objective_id` to the turret's `slot`: a person saying which glass the slot holds. |
| [`bookmark`](#ScopeSession.bookmark) | The bookmark: X and Y in plate millimeters on the selected plate, Z in micrometers. |
| [`bring_up_record`](#ScopeSession.bring_up_record) | What bring-up found, substituted and set aside, for a client that asks later. |
| [`capped_channels`](#ScopeSession.capped_channels) | This scope's channels whose stored gain, exposure or current the attached hardware cannot reach. |
| [`capture_still`](#ScopeSession.capture_still) | Take one image and hand it back with its record; nothing is saved (`manual_capture.start_save_still` saves one). |
| [`channel_auto_gain_lock`](#ScopeSession.channel_auto_gain_lock) | What the camera reached the last time `channel`'s auto-gain was turned off. |
| [`channel_colors`](#ScopeSession.channel_colors) | Every channel of the release and the color it is shown and written in, as red, green and blue weights, each 0 to 1. |
| [`channel_settings`](#ScopeSession.channel_settings) | `channel`'s settings, every one, as `set_channel_settings` writes them. |
| [`channel_slider_maxima`](#ScopeSession.channel_slider_maxima) | Where `channel`'s manual exposure and illumination sliders stop. |
| [`clear_turret_objective`](#ScopeSession.clear_turret_objective) | Leave the turret's `slot` unassigned. |
| [`confirm_objective`](#ScopeSession.confirm_objective) | Answer the objective question: this objective is in the light path. |
| [`control`](#ScopeSession.control) | The control session held now, None when none is. |
| [`controls_lock`](#ScopeSession.controls_lock) | Which of a person's controls the Session locks now, and why: its editing policy, not a refusal. |
| [`create`](#ScopeSession.create) | Build a session and bring its scope up. |
| [`create_empty_protocol`](#ScopeSession.create_empty_protocol) | A protocol with no steps, on this session's labware and timing. |
| [`current_slot_objective_question`](#ScopeSession.current_slot_objective_question) | The objective question for the turret slot in the light path, owed or not. |
| [`delete_step`](#ScopeSession.delete_step) | Remove step `step_index` from `protocol`. |
| [`diagnostic_claim`](#ScopeSession.diagnostic_claim) | Hold the scope for a diagnostic for the length of a `with` block. |
| [`discard_pending_video`](#ScopeSession.discard_pending_video) | Drop every video frame not yet written, a manual recording's and a run's. |
| [`end_control`](#ScopeSession.end_control) | End the control session named by its id: its taker ends it, or the person at the scope. |
| [`engineering_mode`](#ScopeSession.engineering_mode) | Whether the session runs in engineering mode, as `create` began it or `set_engineering_mode` last set it. |
| [`go_to_step`](#ScopeSession.go_to_step) | Go to step `step_index` of `protocol`; return once the camera holds the step's channel and the stage has arrived. |
| [`start_go_to_step`](#ScopeSession.start_go_to_step) | Start going to step `step_index` of `protocol` (the window's click on a step). |
| [`held_by_other`](#ScopeSession.held_by_other) | Whether the scope is held by anything but `run`, the operation a run member returned. |
| [`host_reading`](#ScopeSession.host_reading) | This PC's resources as read over the session's startup; None until its startup motion has ended. |
| [`host_steady_ns`](#ScopeSession.host_steady_ns) | The host's steady time now, in nanoseconds. |
| [`labware_id`](#ScopeSession.labware_id) | The current plate's catalog key, the one `select_labware` selected. |
| [`last_run`](#ScopeSession.last_run) | The last run's operation, live or ended, whoever started it; None before any run. |
| [`last_save_folder`](#ScopeSession.last_save_folder) | The folder of the last file saved, whoever asked for the save. |
| [`light_shown_channel`](#ScopeSession.light_shown_channel) | Light the shown channel's LED at its stored current, or darken it, then put its stored camera settings on the camera. |
| [`live_folder_listing`](#ScopeSession.live_folder_listing) | What the folder `name` under the live folder holds, one level, sorted by name. |
| [`live_folder_path`](#ScopeSession.live_folder_path) | The absolute path that `name`, a name under the live folder, names. |
| [`live_work`](#ScopeSession.live_work) | Everything the session is still doing, each piece from its owner. |
| [`load_plugins`](#ScopeSession.load_plugins) | Load the installed plugins and the built-ins into this session. |
| [`load_protocol`](#ScopeSession.load_protocol) | Load the protocol at `file_path` and put the scope on its plate. |
| [`load_user_settings`](#ScopeSession.load_user_settings) | The user's configuration, as the GUI would configure a scope from it. |
| [`make_logs_zip`](#ScopeSession.make_logs_zip) | Zip the logs, the data folder, the settings the session runs on, the recent protocols and the video receipts. |
| [`start_make_logs_zip`](#ScopeSession.start_make_logs_zip) | Start `make_logs_zip` without waiting for it; returns its `Operation`. |
| [`make_support_report`](#ScopeSession.make_support_report) | Make the full Tech Support Report: the boards, the motors, the camera and the files. |
| [`start_make_support_report`](#ScopeSession.start_make_support_report) | Start `make_support_report` without waiting for it; returns its `Operation`. |
| [`model_at_next_start`](#ScopeSession.model_at_next_start) | The model this scope's next start runs as, when it is not the one running, else None. |
| [`new_protocol`](#ScopeSession.new_protocol) | Build a protocol from this session's settings (the window's New). |
| [`objective_id`](#ScopeSession.objective_id) | The active objective's catalog key. |
| [`objective_question`](#ScopeSession.objective_question) | The question to ask a person before a capture can be stamped with an objective, or None when none is owed. |
| [`plate_position`](#ScopeSession.plate_position) | The stage's position in plate coordinates, on the session's labware. |
| [`plugin_api_level`](#ScopeSession.plugin_api_level) | The plugin API level, an integer that rises with each addition a plugin may rely on. |
| [`plugin_health`](#ScopeSession.plugin_health) | The loaded plugins, the ones that did not load, and their runtime errors. |
| [`plugin_run_in_flight`](#ScopeSession.plugin_run_in_flight) | Count a plugin's run as live work from entry to exit, entered and left on any threads. |
| [`plugins`](#ScopeSession.plugins) | The plugin contract: the namespaces a plugin registers into, as `ctx.plugins`. |
| [`point_steps_at_turret_slot`](#ScopeSession.point_steps_at_turret_slot) | Answer `objective_id`'s turret slot question: its steps now record `slot`. |
| [`protocol_runner`](#ScopeSession.protocol_runner) | The session's run starter: its members start a scan, a protocol, a composite, an autofocus or a z-stack. |
| [`protocol_size_advisory`](#ScopeSession.protocol_size_advisory) | Warn before a protocol of more than 10,000 steps: its size for one scan and for the full run. |
| [`put_live_folder_file`](#ScopeSession.put_live_folder_file) | Write `data` as a new file under the live folder: a wire client's upload. |
| [`remove_outcome_listener`](#ScopeSession.remove_outcome_listener) | Stop `listener` hearing outcomes; a listener never added is a no-op. |
| [`remove_settings_listener`](#ScopeSession.remove_settings_listener) | Stop telling `listener`; a listener never added is a no-op. |
| [`remove_shown_channel_listener`](#ScopeSession.remove_shown_channel_listener) | Stop telling `listener`; a listener never added is a no-op. |
| [`remove_status_listener`](#ScopeSession.remove_status_listener) | Stop telling `listener` of run-state transitions; a listener never added is a no-op. |
| [`rename_step`](#ScopeSession.rename_step) | Give step `step_index` of `protocol` the label `name`; returns its new name. |
| [`renew_control`](#ScopeSession.renew_control) | Renew the control session named by its id, so it does not go silent (`take_control`). |
| [`retire_set_aside_settings`](#ScopeSession.retire_set_aside_settings) | Resolve the provisional-settings state: retire the file set aside. |
| [`run_application_session`](#ScopeSession.run_application_session) | Run the standard startup motion, and wait for it. |
| [`save_bookmark`](#ScopeSession.save_bookmark) | Save where the stage is on `axes` as the bookmark (the window's bookmark buttons). |
| [`save_protocol`](#ScopeSession.save_protocol) | Write a protocol to a file, with this session's Layer Settings. |
| [`scale_bar_enabled`](#ScopeSession.scale_bar_enabled) | Whether captured images are drawn with the scale bar, as `set_scale_bar_enabled` set it. |
| [`select_labware`](#ScopeSession.select_labware) | Make `labware_id` the current plate. Returns whether it changed. |
| [`select_model`](#ScopeSession.select_model) | Save the operator's scope model, for a scope that does not report its own. |
| [`select_objective`](#ScopeSession.select_objective) | Make `objective_id` the active objective. Returns whether it changed. |
| [`start_select_objective`](#ScopeSession.start_select_objective) | Start the pick `select_objective` makes, without waiting for the turret; returns its `Operation`. |
| [`selected_model`](#ScopeSession.selected_model) | The saved scope model: the one `select_model` saved. |
| [`set_channel_settings`](#ScopeSession.set_channel_settings) | Write any of `channel`'s settings, judged whole: all of them are stored, or none. |
| [`set_engineering_mode`](#ScopeSession.set_engineering_mode) | Turn engineering mode on or off. |
| [`set_live_folder`](#ScopeSession.set_live_folder) | Make `folder` the live folder, where captures and runs are saved. |
| [`set_protocol_capture_root`](#ScopeSession.set_protocol_capture_root) | Give `protocol` the capture root that prefixes its runs' file names. |
| [`set_protocol_labware`](#ScopeSession.set_protocol_labware) | Put `protocol` on the plate `labware_id`; returns the key it took. |
| [`set_protocol_schedule`](#ScopeSession.set_protocol_schedule) | Set `protocol`'s period and duration, in seconds; 0 for both is one scan. |
| [`set_scale_bar_enabled`](#ScopeSession.set_scale_bar_enabled) | Draw the scale bar on captured images, or stop, and store it. |
| [`set_step_autofocus`](#ScopeSession.set_step_autofocus) | Turn autofocus on or off for step `step_index` of `protocol`, or for every step. |
| [`set_ui_dispatcher`](#ScopeSession.set_ui_dispatcher) | Set how the process hands a callback to its UI thread. |
| [`setting`](#ScopeSession.setting) | A copy of one setting, named by its dotted path: `'jpg_quality'`, `'video.max_fps'`. |
| [`settings_snapshot`](#ScopeSession.settings_snapshot) | A deep copy of the settings dict, taken under the lock. |
| [`show_channel`](#ScopeSession.show_channel) | Show `channel`: every other LED dark, `channel` lit at its stored current if the shown channel was lit, then its camera settings, or none with no camera connected. |
| [`shown_channel`](#ScopeSession.shown_channel) | The channel the scope shows: its channel, and whether its LED is lit. |
| [`shutdown`](#ScopeSession.shutdown) | Finish what the session is doing, then tear down everything it constructed. |
| [`something_to_stop`](#ScopeSession.something_to_stop) | Whether `MotionAPI.stop_motion` has anything to stop now (the window's STOP lights on it). |
| [`source_path`](#ScopeSession.source_path) | The data folder this session runs on: its scope's, never a copy. |
| [`start_application_session`](#ScopeSession.start_application_session) | Start the standard startup motion without waiting for it; returns its `Operation`. |
| [`start_go_to_bookmark`](#ScopeSession.start_go_to_bookmark) | Start `axes` moving to the bookmark; return the started moves (the window's go-to-bookmark buttons). |
| [`start_go_to_channel_focus`](#ScopeSession.start_go_to_channel_focus) | Start Z moving to `channel`'s saved focus; return the started move (the window's Go To Focus). |
| [`status`](#ScopeSession.status) | What the scope is doing: its work, its axes and its camera, in one read. |
| [`take_back_control`](#ScopeSession.take_back_control) | End whatever control session is held, and stop the run or recording taken in it, as `end_control`. |
| [`take_control`](#ScopeSession.take_control) | Take the one control session: from now on only work in it writes to the scope. |
| [`tiling_config`](#ScopeSession.tiling_config) | The tiling grids this installation offers: the scope's copy, read at bring-up. |
| [`turret_objective`](#ScopeSession.turret_objective) | The objective bound to the turret's `slot`, or None while it holds none. |
| [`turret_slot_questions`](#ScopeSession.turret_slot_questions) | What to ask about `protocol`'s turret slots: one question per objective, or none. |
| [`unload_plugins`](#ScopeSession.unload_plugins) | Unload each loaded plugin, last loaded first. |
| [`update_settings`](#ScopeSession.update_settings) | Write one setting, named by its dotted path: `'video.max_fps'`, `'zstack.range'`. |
| [`update_step`](#ScopeSession.update_step) | Rewrite a step of `protocol` from this session's settings and live position. |
| [`user_settings_file`](#ScopeSession.user_settings_file) | The file the installation at `source_path` keeps its user configuration in. |

**Fields**

- <a id="ScopeSession.manual_capture"></a>`manual_capture`: `ManualCaptureController` -- The manual still, one at a time, captured and saved (`ManualCaptureController`).
- <a id="ScopeSession.manual_recording"></a>`manual_recording`: `ManualRecordingController` -- The manual recording, from start to its finished file (`ManualRecordingController`).
- <a id="ScopeSession.post_processing"></a>`post_processing`: `PostProcessingAPI` -- The post-processing builds: stitch, z-project, composite, video, enhance, cell count and graph (`PostProcessingAPI`).
- <a id="ScopeSession.scope"></a>`scope`: `Lumascope` -- The microscope this session drives (`Lumascope`).

<a id="ScopeSession.acting_in_control"></a>
### `ScopeSession.acting_in_control`

```python
def acting_in_control(self, session_id: str) -> Iterator[ControlSession]
```

Marks: in-process.

Act in the control session named by its id for the length of a `with` block.

Every call the block makes on this thread is the session's, and so
is the lane work it hands on. A callback the API runs on a thread of
its own -- an operation's done-callback -- runs outside the block,
and is refused as any non-holder's call while the session is held.
The block renews the session as it enters and as it leaves, and the
session cannot go silent while it runs (`take_control`).

**Args**

- `session_id`: The `id` the session was taken with.

**Yields**

The session.

**Raises**

- `ControlSessionRefusedError`: `'control_session_ended'`, no session is held, or the live one has another id. The block did not run.

**Outcomes**

- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_ended`

<a id="ScopeSession.add_outcome_listener"></a>
### `ScopeSession.add_outcome_listener`

```python
def add_outcome_listener(self, listener: Callable[[Notification], None]) -> None
```

Marks: in-process; event: [`Notification`](#Notification).  
Raises nothing.

Hear every outcome the scope reports from now on.

Each `Notification` carries its `kind`, words, `reason`,
`remedy`, `outcome_id` and `shown`: an outcome muted when it
happened (an unattended run, the dedup window, shutdown) arrives with
`shown` False, and arrives again with the same `outcome_id` and
`shown` True if it is later shown.

Bring-up has happened by the time a session exists; pass the listener
to `create(outcome_listener=...)` to hear it. The outcomes heard are
every session's in this process, as the notification center is one
per process. `shutdown()` removes the listener.

**Args**

- `listener`: Called as `listener(notification)` once per delivery, on the thread that reported it, so it must return promptly and must not wait on the scope.

<a id="ScopeSession.add_settings_listener"></a>
### `ScopeSession.add_settings_listener`

```python
def add_settings_listener(self, listener: Callable[[tuple[str, ...]], None]) -> None
```

Marks: in-process; event: [`SettingsChanged`](#SettingsChanged).  
Raises nothing.

Call `listener(paths)` after each write that stores settings.

Whoever wrote them -- the GUI, a client, a script, the camera
storing what it applied.

**Args**

- `listener`: Called as `listener(paths)`, `paths` every dotted path that write stored: a member that writes several settings calls once. Called on the writer's thread, outside the settings lock, so a GUI listener schedules its drawing.

<a id="ScopeSession.add_shown_channel_listener"></a>
### `ScopeSession.add_shown_channel_listener`

```python
def add_shown_channel_listener(self, listener: Callable[[str, bool], None]) -> None
```

Marks: in-process; event: [`ShownChannel`](#ShownChannel).  
Raises nothing.

Tell `listener` `(channel, lit)` each time the shown channel moves, or the session lights or darkens it.

The session's own acts are told: `show_channel`,
`light_shown_channel` and `go_to_step`, and a run's step when it
moves the shown channel. Every LED change, whoever made it -- a raw
LED write, a run's light, its end policy -- is an `led` event
(`scope.illumination.add_led_listener`).

**Args**

- `listener`: Called as `listener(channel, lit)`, the channel now shown and whether its LED is lit, on the thread that changed it, so a GUI listener schedules its drawing.

<a id="ScopeSession.add_status_listener"></a>
### `ScopeSession.add_status_listener`

```python
def add_status_listener(self, listener: Callable[[], None]) -> None
```

Marks: in-process; event: [`Status`](#Status).  
Raises nothing.

Call `listener()` once now and again at each change of `status`'s run state.

Over REST, the event stream sends the session's `status` at each
change, in the order the changes happen: every field read at the
edge but the camera's, which is asked just after; a field that
changes with no edge (an axis, a part, the camera) is as of that
edge.

**Args**

- `listener`: Called with no arguments at each run-state transition, and once now; it re-reads whatever state it shows.

<a id="ScopeSession.add_step"></a>
### `ScopeSession.add_step`

```python
def add_step(
    self,
    protocol: Protocol,
    *,
    channels: Iterable[str] | None = None,
    at: PlateLocation | None = None,
    before_step_index: int | None = None,
    after_step_index: int | None = None,
    use_zstacking: bool = False,
) -> list[str]
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/add_step`.

Add a step to `protocol` from this session's settings and live position.

One step per channel whose `acquire` is set, at the live stage
position on the protocol's plate, with the current objective, in
the settings' channel order (the window's Add Step). It is refused
when nothing would be added.

Returns the inserted step names, in protocol order: each stack's
slices when stacked.

**Args**

- `protocol`: The protocol the steps are added to.
- `channels`: The channels to add a step for, in that order, instead of the acquiring channels: each takes its stored settings, and one whose `acquire` is None is added as an image step, so a caller adds without changing the settings. None (the default) adds one step per acquiring channel.
- `at`: Where on the protocol's plate the steps are, instead of the live position: X and Y in mm, Z in um. None on an axis this scope has no motor for is no position there; on an axis it moves, it is refused. None (the default) takes the live position.
- `before_step_index`: The step the new steps are placed before.
- `after_step_index`: The step the new steps are placed after. With neither given, they follow the last step; both given is refused.
- `use_zstacking`: Make each added step a z-stack of the stored z-stack settings, as `new_protocol` does for its steps; the protocol's other steps are left as they are.

**Raises**

- `AxisMovingError`: `'axis_moving'`, with no `at`, an axis is moving, so the live position is a place it is passing through. Nothing is added.
- `ProtocolRunRefusedError`: `'position_unknown'`, an axis does not know its position; `'no_acquiring_channel'`, no channel acquires; `'step_position_missing'`, `at` is None on an axis this scope moves; `'positions_outside_travel'`, `at` lies outside the stage's travel. With `use_zstacking`, also `'zstack_not_configured'`, `'positions_unreachable'` or `'zslices_outside_travel'`, as `apply_zstacking` refuses the stored stack. Nothing is added.
- `ObjectiveUnknownError`: the objective in the light path is unknown, as `ScopeSession.objective_id` refuses (`'slot_unassigned'`, the turret's current slot has no objective). Nothing is added.
- `ConfigurationDefectError`: `'channels_unresolved'`, `channels` is given and this scope's channels could not be resolved. Nothing is added.
- `ArgumentRefusedError`: `'channel_unknown'`, a name in `channels` is not a channel; `'not_a_number'`, an axis of `at` is NaN.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope has no channel named in `channels`; `'not_connected'`, with no `at`, the model's motor controller is not connected, so there is no live position. Nothing is added.
- `StepNotFoundError`: `'no_such_step'`, an impossible `before_step_index` / `after_step_index`.
- `StepEditRefusedError`: `'step_value_refused'`, both given.

**Outcomes by REST status**

- 409: [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `position_unknown`, `no_acquiring_channel`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unassigned`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `step_position_missing`, `positions_outside_travel`, `zstack_not_configured`, `positions_unreachable`, `zslices_outside_travel`; [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`; [`StepNotFoundError`](#StepNotFoundError): `no_such_step`; [`StepEditRefusedError`](#StepEditRefusedError): `step_value_refused`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.app_version"></a>
### `ScopeSession.app_version`

```python
app_version: str | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/app_version`.  
Raises nothing.

The application's version, `4.0.0-beta36`; None where the build has none.

`version.txt`'s first line, through its one reader. A build with no
readable `version.txt` answers None rather than a name it does not
have.

<a id="ScopeSession.apply_focus_to_channel_steps"></a>
### `ScopeSession.apply_focus_to_channel_steps`

```python
def apply_focus_to_channel_steps(self, protocol: Protocol, channel: str) -> int
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/apply_focus_to_channel_steps`.

Save the live Z as `channel`'s focus and as the Z of its every step.

A slice of a z-stack takes the Z plus its offset from its channel's
reference slice, so each stack is placed with its reference at the
Z and keeps its spacing. Returns how many steps took it.

**Args**

- `protocol`: The protocol whose steps of `channel` take the Z.
- `channel`: The channel whose focus is saved and whose steps take it.

**Raises**

- `ProtocolRunRefusedError`: `'positions_unreachable'` -- this scope has no Z axis. Nothing is written.
- `AxisStateUnknownError`: Z lost its reference. Nothing is written.
- `AxisMovingError`: `'axis_moving'`, Z is moving, so its number is a place it is passing through. Nothing is written.
- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope has no `channel`.
- `ConfigurationDefectError`: `'channels_unresolved'`, this scope's channels could not be resolved. Nothing is written.

**Outcomes by REST status**

- 409: [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `positions_unreachable`; [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.apply_remedy"></a>
### `ScopeSession.apply_remedy`

```python
def apply_remedy(self, remedy: RemedyName) -> int | tuple[UsbIdentityBindings, ...]
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/apply_remedy`.

Take the action an outcome named as its remedy, and return its answer.

The GUI's offer and a REST caller answer an outcome through this,
sending back the `member` of the `Remedy` the outcome carried;
only the remedies listed below are taken. The remedy still decides
whether it applies now, and refuses if not.

**Args**

- `remedy`: The name of the remedy taken, the `member` of the `Remedy` the outcome carried: `recover_file_writer` gives up on a finished run's unwritten images and unlocks its stuck file writer; `repair_camera_driver` installs LumaViewPro's driver for a Lumascope Classic and binds its USB identities to it, on the scope PC's desktop, where Windows asks for an administrator's approval.

**Returns**

The remedy's own answer: `recover_file_writer` answers how many of the run's images it gave up on, `repair_camera_driver` the camera's USB identity bindings read after the repair.

**Raises**

- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, the file writer's recovery while a run, a diagnostic or a home holds the scope: the writer is recovered only while the scope is held by nothing, so no live run's captures are given up on.
- `FileWriterNotStuckError`: the file writer's recovery when no write has stopped making progress; the writer will finish on its own, and recovering would lose images for nothing.
- `CameraDriverRepairRefusedError`: the repair's `'repair_needs_windows'`, `'repair_needs_installed_build'`, `'repair_needs_driver_package'` (the installation is missing the Classic driver's files), `'no_classic_bindings'`, `'driver_already_ours'` (a camera is up, or every present device is on LumaViewPro's driver), `'repair_declined'` when the administrator's approval was not given, or `'driver_not_accepted'` when Windows did not take the package (declined at its question, or refused).
- `CameraDriverRepairFailedError`: The repair's step could not start, could not write its log, did not finish, ended unsuccessfully, or left a present device off LumaViewPro's driver; the words name its log folder.
- `CameraUsbLookupFailedError`: The bindings could not be read.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`FileWriterNotStuckError`](#FileWriterNotStuckError): `file_writer_not_stuck`; [`CameraDriverRepairRefusedError`](#CameraDriverRepairRefusedError): `repair_declined`, `driver_not_accepted`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CameraDriverRepairRefusedError`](#CameraDriverRepairRefusedError): `repair_needs_windows`, `repair_needs_installed_build`, `repair_needs_driver_package`, `no_classic_bindings`, `driver_already_ours`
- 500: [`CameraDriverRepairFailedError`](#CameraDriverRepairFailedError): `camera_driver_repair_failed`; [`CameraUsbLookupFailedError`](#CameraUsbLookupFailedError): `camera_usb_lookup_failed`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.apply_tiling"></a>
### `ScopeSession.apply_tiling`

```python
def apply_tiling(self, protocol: Protocol, tiling: str) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/apply_tiling`.

Expand each step of `protocol` not yet tiled into the tile grid `tiling`.

Steps already tiled keep their tiles. The tiles are spaced for the
configured frame, binning and tile overlap, laid out on the
protocol's own plate.

**Args**

- `protocol`: The protocol whose steps are tiled.
- `tiling`: The grid, one of `tiling_config.available`, such as `'3x3'`.

**Raises**

- `ProtocolRunRefusedError`: `'tiling_unknown'`, `tiling` is not a grid this installation offers; `'already_tiled'`, every step of the protocol is; `'step_position_missing'`, a step has no position on an axis the tiles move; `'objective_not_in_catalog'`, a step's objective is not in the catalog; `'tiling_scale_unknown'`, the optics give no field of view to space the tiles by; `'positions_unreachable'`, the scope has no X/Y motor; `'tiles_outside_travel'`, a tile falls outside the stage's travel. Nothing changes.
- `CatalogNameRefusedError`: `'labware_unknown'`, the protocol's plate is not in the catalog. Nothing changes.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `tiling_unknown`, `already_tiled`, `step_position_missing`, `objective_not_in_catalog`, `tiling_scale_unknown`, `positions_unreachable`, `tiles_outside_travel`; [`CatalogNameRefusedError`](#CatalogNameRefusedError): `labware_unknown`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.apply_zstacking"></a>
### `ScopeSession.apply_zstacking`

```python
def apply_zstacking(self, protocol: Protocol) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/apply_zstacking`.

Expand every step of `protocol` not already in a stack into the stored z-stack.

The stack is the stored `zstack`, as `new_protocol` and
`add_step` stack: its extent `zstack.range` and slice spacing
`zstack.step_size` in micrometers, and `zstack.position`, where
each step's Z sits in its stack. A caller wanting another stack
writes those settings first.

**Args**

- `protocol`: The protocol whose steps are stacked.

**Raises**

- `ProtocolRunRefusedError`: `'zstack_not_configured'`, the stored range or step size is not greater than zero (the shipped default); `'positions_unreachable'`, the scope has no Z motor; `'step_position_missing'`, a step has no position on an axis this scope moves; `'zslices_outside_travel'`, a slice falls outside the Z travel. Nothing changes.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `zstack_not_configured`, `positions_unreachable`, `step_position_missing`, `zslices_outside_travel`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.assign_turret_objective"></a>
### `ScopeSession.assign_turret_objective`

```python
def assign_turret_objective(self, slot: int, objective_id: str) -> None
```

Marks: sets [`turret_objective`](#ScopeSession.turret_objective); enters: `guarded_write`.  
Route: `PUT /api/v1/turret_objective`; it answers [`turret_objective`](#ScopeSession.turret_objective) as read after the write, not what this member returns.

Bind `objective_id` to the turret's `slot`: a person saying which glass the slot holds.

Records that a person has confirmed the objective for this light
path, as `confirm_objective` does, so `objective_question` no
longer owes the question for want of one. Binding the objective the
slot already holds changes no slot and records the confirmation,
under a hold too.

**Args**

- `slot`: The turret slot, 1-4.
- `objective_id`: The objective's catalog key.

**Raises**

- `HardwareCommandRefusedError`: `'axis_absent'`, the scope has no turret, said before `slot` or `objective_id` is judged; or a run, a diagnostic or a recording holds the scope and `objective_id` is not the slot's assignment (`'exclusive_activity_running'`). Nothing is written.
- `PositionOutOfRangeError`: `slot` is not a slot number 1-4.
- `CatalogNameRefusedError`: `'objective_not_in_catalog'`, `objective_id` is not exactly a catalog key.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`; [`CatalogNameRefusedError`](#CatalogNameRefusedError): `objective_not_in_catalog`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.bookmark"></a>
### `ScopeSession.bookmark`

```python
bookmark: PlateLocation  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/bookmark`.  
Raises nothing.

The bookmark: X and Y in plate millimeters on the selected plate, Z in micrometers.

What `save_bookmark` stored (or the window's Set All Bookmarks), in
the frame the go-to-bookmark moves read it in.

<a id="ScopeSession.bring_up_record"></a>
### `ScopeSession.bring_up_record`

```python
bring_up_record: BringUpRecord  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/bring_up_record`.  
Raises nothing.

What bring-up found, substituted and set aside, for a client that asks later.

Which parts came up and, for each that did not, why; what bring-up
used in place of a saved setting the camera could not take, the
saved value beside it; and the settings file set aside with its
reason, while the app runs on the shipped template. A client given
to `create(outcome_listener=...)` heard these as outcomes; this is
the same facts held, read-through from the scope and the settings
store, for one that connects afterwards.

<a id="ScopeSession.capped_channels"></a>
### `ScopeSession.capped_channels`

```python
capped_channels: tuple[str, ...]  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

This scope's channels whose stored gain, exposure or current the attached hardware cannot reach.

A stored value outside the camera's range is kept as stored and
applied at the camera's limit (`CameraAPI.applied_gain_db_for` and
kin), and a stored current above the LED board's maximum is lit at
the maximum, so a display shows the stored value beside the one in
force. In the scope's channel order. A limit not known caps nothing:
no camera, or the camera's range not read
(`CameraAPI.setting_limits` raises), for gain and exposure; no LED
board, for current. A wire client asks per value: `channel_settings`
against `scope.camera.applied_gain_db_for` and
`applied_exposure_ms_for` (`capped`), and `illumination_ma`
against `scope.capabilities.led_max_ma`.

<a id="ScopeSession.capture_still"></a>
### `ScopeSession.capture_still`

```python
def capture_still(
    self,
    channel: str | None = None,
    *,
    force_to_8bit: bool = True,
    accept_dark: bool = False,
    exclude_sources: tuple[FrameValiditySource, ...] = (),
    all_ones_check: bool = False,
    timeout_s: float = 0.0,
    frames_summed: int = 1,
    sum_delay_s: float = 0.0,
    sum_iteration_callback: Callable[[SumProgress], None] | None = None,
    exposed_after_call: bool = False,
) -> CapturedStill
```

Marks: in-process.

Take one image and hand it back with its record; nothing is saved (`manual_capture.start_save_still` saves one).

In-process: a CapturedStill has no wire form. On the wire it is
`POST /api/v1/still`, at the camera's own depth, taking every
argument but `force_to_8bit`, `exclude_sources` and
`sum_iteration_callback`: the record as JSON, then the image's
bytes; a Python caller is handed the array.

**Args**

- `channel`: Must name the shown channel (else `'channel_not_shown'`): the camera takes that channel's stored exposure, gain and auto-gain for the frame, and keeps them. After a raw camera write (`CameraAPI.set_gain_db`, `set_exposure_ms`, `apply`) the camera holds no channel's settings, and none are written: the raw values stand, and the record's `held_channel` is None. None (the default) takes the camera as it is set.
- `force_to_8bit`: Convert the image to 8 bits; False keeps the camera's depth (`CapturedStill.significant_bits`).
- `accept_dark`: Skip the dark-frame judgment: a frame with essentially no lit pixel while a channel is lit is kept at once, its record's `dark` None. False (the default) retries such a frame until `timeout_s` and then keeps it, its record's `dark` True.
- `exclude_sources`: Hardware changes to ignore for validity, e.g. `(FrameValiditySource.Z_MOVE,)`. The frame returned can predate an excluded change, so a frame that is measured or recorded never excludes one.
- `all_ones_check`: Measure the frame's saturation: a blown frame is grabbed again once and, blown again, kept; the record carries the fraction either way. False leaves both None.
- `timeout_s`: Seconds each grab keeps taking frames for one that passes its checks, once the stale frames are passed over, from 0 to 30 days; 0, the default, gives each grab one try.
- `frames_summed`: How many frames are summed into the image; above 100, 100 are, the record's `frames_summed` says 100, and the capture, once taken, reports one `ValueClampedNotice`.
- `sum_delay_s`: The wait, in seconds, between summed frames.
- `sum_iteration_callback`: Called after each summed frame with how far the sum has got (`SumProgress`), on the camera's lane; None calls nothing. A still of one frame calls nothing.
- `exposed_after_call`: True keeps only a frame exposed after this call, for a caller that changed what the camera sees outside LVP (its own light or shutter) and waited for it to settle. False (the default) waits for LVP's own changes only, so the frame can predate a change made outside LVP.

**Returns**

CapturedStill: The image and the instrument's record of its frame.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel; `'out_of_range'`, `frames_summed` is not a whole number of at least 1; `'not_a_number'` or `'out_of_range'`, a time is not a wait from 0 to 30 days, or the wait for the capture and every frame of its sum together is longer. Nothing is captured.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope has no `channel`; `'not_connected'`, naming the camera, with none connected or one removed during the capture; `'camera_not_streaming'`, its feed is stopped; `'channel_not_shown'`, `channel` is not the shown channel, nothing captured; `'other_led_lit'`, given `channel`, an LED other than its own is lit before the grab (nothing captured) or lit the frame; `'exclusive_activity_running'`, a run, a diagnostic or a home holds the scope and this call is not made under it.
- `ConfigurationDefectError`: `'channels_unresolved'`, this scope's channels could not be resolved. Nothing is captured.
- `CaptureFailedError`: `'no_frame'`, the camera delivered none within its grab window; `'deadline_expired'`, changes kept landing until the deadline passed; `'no_fresh_frame'`, frames came but none within the grab's bound counted for the `setting` changed; `'chunk_rejected'`, frames counted but none at the `setting` asked; `'record_read_failed'`, a frame came but the camera did not answer a read of the gain, exposure or black level its record needs, so it was not kept.
- `CameraSettingRejected`: given `channel`, the camera did not take one of its settings: `'camera_rejected'`, it refused one or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; `'camera_read_failed'`, the camera's gain and exposure range could not be read, so none was sent. Nothing was captured.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `camera_not_streaming`, `channel_not_shown`, `other_led_lit`, `exclusive_activity_running`, `not_on_this_scope`, `not_connected`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`, `out_of_range`, `not_a_number`
- [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`
- [`CaptureFailedError`](#CaptureFailedError): `no_frame`, `deadline_expired`, `no_fresh_frame`, `chunk_rejected`, `record_read_failed`
- [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`

<a id="ScopeSession.channel_auto_gain_lock"></a>
### `ScopeSession.channel_auto_gain_lock`

```python
def channel_auto_gain_lock(self, channel: str) -> AutoGainLock | None
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/channel_auto_gain_lock`.

What the camera reached the last time `channel`'s auto-gain was turned off.

The lock the camera's arm took the last time a write turned
`channel`'s auto-gain off with no gain or exposure beside it
(`set_channel_settings(channel, auto_gain=False)`): its `state`
says whether the camera converged, hit the exposure ceiling or floor,
or reported nothing usable, and is None when no auto-gain was running or the camera did not hold the
channel. It describes that turning off, not the channel now: a later
turning on, a step's values or a stored gain leave it as it was.
None when the channel's auto-gain has not been turned off since the
session started.

**Args**

- `channel`: The channel read.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel.

**Outcomes by REST status**

- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`

<a id="ScopeSession.channel_colors"></a>
### `ScopeSession.channel_colors`

```python
channel_colors: dict[str, tuple[float, float, float]]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/channel_colors`.

Every channel of the release and the color it is shown and written
in, as red, green and blue weights, each 0 to 1.

Every capture, recording, build and view takes a channel's color
from here, the run and each build as it starts.
A channel's `display_color` setting, a `'#rrggbb'` color at full
brightness, overrides its color; null is no override. Without one,
a channel this unit carries takes the unit's color (its record's,
which a board's Channels block may give), and any other channel the
release's, so a folder captured on another unit still has one.

**Raises**

- `InstallationFileError`: the installation's `scopes.json` is unusable.

**Outcomes by REST status**

- 500: [`InstallationFileError`](#InstallationFileError): `installation_file_unusable`

<a id="ScopeSession.channel_settings"></a>
### `ScopeSession.channel_settings`

```python
def channel_settings(self, channel: str) -> ChannelSettings
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/channel_settings`.

`channel`'s settings, every one, as `set_channel_settings` writes them.

A setting the channel does not carry reads None (stimulation on a
transmitted channel). On a scope with no Z axis `autofocus` reads
False, as a run and a protocol build read it; the stored setting is
not changed.

**Args**

- `channel`: The channel read.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel.

**Outcomes by REST status**

- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`

<a id="ScopeSession.channel_slider_maxima"></a>
### `ScopeSession.channel_slider_maxima`

```python
def channel_slider_maxima(self, channel: str) -> ChannelSliderMaxima
```

Marks: in-process; reads (changes nothing).

Where `channel`'s manual exposure and illumination sliders stop.

Display hints for a control, never a bound: a typed value may exceed
either, up to the camera's or the LED board's limit; past it the
write sets the limit and tells `ValueClampedNotice`. In-process
only: a wire client reads the bounds in
`scope.camera.setting_limits` and `scope.capabilities.led_max_ma`.
The illumination maximum is None for a channel with no LED on this
scope; the camera's maxima are None while its range is not known
(`CameraAPI.setting_limits` raises), and the illumination maximum
is answered whatever the camera's.

**Args**

- `channel`: The channel read.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel.

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`

<a id="ScopeSession.clear_turret_objective"></a>
### `ScopeSession.clear_turret_objective`

```python
def clear_turret_objective(self, slot: int) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/clear_turret_objective`.

Leave the turret's `slot` unassigned.

Logged for every host: with that slot in the light path the active
objective is now unknown, and a support bundle can only explain a
capture refused for that afterwards if the clear is in the record.

**Args**

- `slot`: The turret slot cleared, 1-4.

**Raises**

- `HardwareCommandRefusedError`: `'axis_absent'`, the scope has no turret, said before `slot` is judged; or a run, a diagnostic or a recording holds the scope and the slot has an assignment (`'exclusive_activity_running'`). Nothing is written.
- `PositionOutOfRangeError`: `slot` is not a slot number 1-4.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.confirm_objective"></a>
### `ScopeSession.confirm_objective`

```python
def confirm_objective(self, objective_id: str, slot: int | None = None) -> bool
```

Marks: enters: `lane_call`, `guarded_write`.  
Route: `POST /api/v1/confirm_objective`.

Answer the objective question: this objective is in the light path.

On a turret scope, assigns the objective to `slot`
(`assign_turret_objective`, which records the confirmation): the
answer records the glass in a slot and never turns the turret. With no
turret, selects it (`select_objective`), which records the
confirmation as the objective id. Records that a person has
confirmed the objective for this light path, turret or turretless,
so a scope brought up with the other asks again. Returns whether the
active objective changed.

**Args**

- `objective_id`: The objective's catalog key.
- `slot`: The turret slot, 1-4, the objective is in; required on a turret scope, and refused on a scope with none. None is the default.

**Raises**

- `ArgumentRefusedError`: `'slot_required'`, no `slot` on a turret scope. Nothing is written.
- `HardwareCommandRefusedError`: `'axis_absent'`, a `slot` on a scope with no turret. Nothing is written.
- `CatalogNameRefusedError`: `'objective_not_in_catalog'`, `objective_id` is not exactly a catalog key. Nothing is written.
- `PositionOutOfRangeError`: `slot` is not a slot number 1-4.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `slot_required`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`CatalogNameRefusedError`](#CatalogNameRefusedError): `objective_not_in_catalog`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.control"></a>
### `ScopeSession.control`

```python
control: ControlSession | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/control`.  
Raises nothing.

The control session held now, None when none is.

<a id="ScopeSession.controls_lock"></a>
### `ScopeSession.controls_lock`

```python
controls_lock: ControlsLock  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

Which of a person's controls the Session locks now, and why: its editing policy, not a refusal.

The run surface is held by a run by its kind, a diagnostic as one (a
characterization and the support report share its claim), a home,
a finished run's files still writing, or a control session; the
whole surface also by a live manual recording. A wire client reads
it in `status`. It locks for the holder of a control session too:
it is the GUI's editing policy, and the GUI is never the holder.

<a id="ScopeSession.create"></a>
### `ScopeSession.create`

```python
@classmethod
def create(
    cls,
    settings: dict,
    source_path: FilePath | None = None,
    *,
    simulate: bool = False,
    warn_pre_release: bool = True,
    engineering_mode: bool = False,
    no_engineering: bool = False,
    simulated: SimulatedScope | None = None,
    outcome_listener: Callable[[Notification], None] | None = None,
    settings_file: FilePath | None = None,
    on_progress: ProgressCallback | None = None,
    drawing_gpu: DrawingGpu | None = None,
) -> ScopeSession
```

Marks: in-process.

Build a session and bring its scope up.

The GUI, REST and scripts all build their session here, passing what
only a host knows as the keyword arguments below. The session's data
folder and catalogs are its scope's.

A process that has not started its logging starts the log folder
here, as `load_user_settings` does; `lumascope.configure_logging`
called first starts it earlier, or opens no file. The settings' log
level and autofocus score log are applied to the process's logging
first, so every host logs as its settings say, bring-up included.

The scope is brought up before this returns (configured from the
settings, then the camera start gate released) and is torn down by
`shutdown()`.

**Args**

- `settings`: The user configuration the session configures the scope from (`load_user_settings` reads the installation's). The session holds its own copy: the dict stays the caller's, unchanged, and a write into it afterwards changes no setting (`update_settings` does). The copy is completed from the shipped template as a stored file is, and every value in it is held to the ranges a write is.
- `source_path`: The data folder the factory builds the scope on; None (the default) is the installation's own folder.
- `simulate`: Build a simulated scope (the model from `settings['microscope']`, the motor board's tier from `settings['simulator_tier']`).
- `warn_pre_release`: Whether this construction fires the pre-release FutureWarning -- the factory's own call and the scope constructor's. A host that ships with the API passes False; a separately shipped caller leaves the default.
- `engineering_mode`: The session's engineering mode to begin with; a plugin may turn it on when the host loads plugins.
- `no_engineering`: For Etaluma's own builds; a caller leaves it False. True makes `load_plugins` leave out the installed plugin named `etaluma_engineering`, as if it were not installed.
- `simulated`: The scope a simulated session is built as and the faults it shows from bring-up on (`SimulatedScope`, the simulator surface's); None (the default) is the declared model with no fault. Refused unless `simulate`.
- `outcome_listener`: Heard from before the scope is built, so it hears what bring-up reports; the session's `add_outcome_listener` says what it receives. A factory that raises takes it back; otherwise the session's `shutdown()` does.
- `settings_file`: The file the session saves its settings to, one second after the first unsaved write and once at `shutdown()`, whole or not at all; the hosts name the installation's `user_settings_file(source_path)`. None (the default) saves nothing: a script's or a test's handed dict stays in memory. Writes are kept unsaved, and the session says so once (`SettingsNotSavedNotice`), while the settings are provisional or when the scope found no hardware at bring-up. Saving starts once the scope is up, so a factory that raises writes no file.
- `on_progress`: Told before each of bring-up's steps (each part connected, then the scope configured), with the share of the steps already done, 0 to 75, and the step's words, on this call's thread, so a caller running this off its UI thread can say what bring-up is doing. A raise from it is a raise from here, and the teardown runs as for any other. None (the default) reports the steps to the log only.
- `drawing_gpu`: The GPU the host's window draws on, as its OpenGL context names it, read on the thread that owns the context; the startup reading judges it against the discrete GPU of a PC Windows types as hybrid. None (the default) for a host with no window: nothing drawn is judged.

**Raises**

- `ArgumentRefusedError`: `'not_an_installation'`, a `source_path` that holds no `data/settings.json` template. `'needs_simulated_scope'`, `simulated` without `simulate`: a real scope's file lane writes to a real drive, and only a simulated scope's boards and camera take a fault. `'needs_simulated_camera'`, the record's `camera_stall`, `focal_spread_um` or `camera_supports_high_conversion_gain` for a model simulated with an FX2 or with `camera_present` False (`argument` names the scope's `sim_camera_stall`, `sim_focal_spread_um` or `sim_camera_supports_high_conversion_gain`). `'not_injectable_on_board'`, its `model_answer`, `refused_stream_starts`, `refused_camera_writes`, `refused_camera_reads` or `camera_usb_bindings` for a scope whose board or camera cannot show it; `'fault_unknown'`, its `refused_stream_starts`, `refused_camera_writes` or `refused_camera_reads` with `camera_present` False, a camera the scope does not have; `'fault_bound'`, a negative `refused_stream_starts` or a refusal's count below 1; `'not_offered'`, a node or an answer the camera's write does not give. `'wrong_kind'`, a block of `settings` that is not the kind the shipped template holds (`argument` names it). `'gain_range_inverted'`, the auto-gain range in `settings` with its minimum gain above its maximum (`argument` names `protocol.autogain`). `'needs_simulated_firmware'`, the record's `unit_config` for a scope whose motor board is not the simulated motor firmware: the `fast` simulator tier (chosen, or run where this machine has no MicroPython runtime, which the words then say), or a model with no EL-0940 motor board; `'missing_key'` or `'wrong_kind'`, a `unit_config` without the `Microscope`, `Axis Present` or `IniFiles` the simulator boots it by, or one marking no axis present; `'not_offered'`, a register table its `IniFiles` names that the simulated firmware does not carry (`argument` names the scope's `sim_unit_config` throughout).
- `SettingRefusedError`: `'wrong_kind'` or `'out_of_range'`, a value in `settings` the writer refuses: a dict handed to a session is a write of every key at once, held to the same ranges.
- `ScopeInUseError`: `'scope_in_use'`, a session with `simulate=False` asked for while another LumaViewPro, REST server or script drives the microscope, or while another real scope in this process is open. Nothing was opened.
- `CatalogNameRefusedError`: `'model_unknown'`, the scope is to be built as a model the catalog does not list: the stored `microscope` with no motor board reporting a model to stand in its place, or, for a simulated scope, `simulated.model` (`argument` names the stored setting or `simulated`). Nothing it started is left running.
- `InstallationFileError`: an installation data file the scope is built from is missing, unreadable, or not the shape its reader needs; `file_path` names it. The installation is at fault, not `settings`. Nothing it started is left running.
- `DriverNotLiveError`: with `simulate`, a simulated board that never answered as the scope came up. Nothing it started is left running.

**Outcomes**

- [`ScopeInUseError`](#ScopeInUseError): `scope_in_use`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_an_installation`, `needs_simulated_scope`, `needs_simulated_camera`, `not_injectable_on_board`, `fault_unknown`, `fault_bound`, `not_offered`, `wrong_kind`, `gain_range_inverted`, `needs_simulated_firmware`, `missing_key`
- [`SettingRefusedError`](#SettingRefusedError): `wrong_kind`, `out_of_range`
- [`CatalogNameRefusedError`](#CatalogNameRefusedError): `model_unknown`
- [`InstallationFileError`](#InstallationFileError): `installation_file_unusable`
- [`DriverNotLiveError`](#DriverNotLiveError): `driver_not_live`

<a id="ScopeSession.create_empty_protocol"></a>
### `ScopeSession.create_empty_protocol`

```python
def create_empty_protocol(self) -> Protocol
```

Route: `POST /api/v1/create_empty_protocol`.

A protocol with no steps, on this session's labware and timing.

Needs no objective: it has no step to stamp one into, so it can be
created while the objective in the light path is unknown -- at
startup, before the turret is in a known slot. Steps added later
carry the objective they were taken with.

**Raises**

- `ProtocolScheduleRefusedError`: the stored period or duration is one no protocol can run.

**Outcomes by REST status**

- 422: [`ProtocolScheduleRefusedError`](#ProtocolScheduleRefusedError): `schedule_not_runnable`

<a id="ScopeSession.current_slot_objective_question"></a>
### `ScopeSession.current_slot_objective_question`

```python
current_slot_objective_question: ObjectiveQuestion  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/current_slot_objective_question`.

The objective question for the turret slot in the light path, owed or not.

Ask, at any time, which objective is in the turret slot in the light
path -- to change its assignment or to give an unassigned slot one --
where `objective_question` asks only when it is owed. The question
is that read's, proposing the slot's assignment, so an unchanged
answer leaves the slot as it is. The answer goes back
through `confirm_objective` with the slot the question names, which
is the slot written even if the turret has moved since. On a scope
without a turret the question names no slot and proposes the
selected objective once one has been confirmed, the catalog
default before.

This read refuses nothing during a run or with provisional
settings; the answer's write does refuse a change while an activity
holds the scope, and one made while settings are provisional is kept
in memory like any other setting's, and not saved
(`bring_up_record.settings_set_aside`).

**Raises**

- `ObjectiveUnknownError`: `'slot_unknown'`, the slot in the light path is unknown -- the turret is turning or has not been homed.

**Outcomes by REST status**

- 409: [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`

<a id="ScopeSession.delete_step"></a>
### `ScopeSession.delete_step`

```python
def delete_step(self, protocol: Protocol, step_index: int) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/delete_step`.

Remove step `step_index` from `protocol`.

**Args**

- `protocol`: The protocol the step is removed from.
- `step_index`: The step removed, counted from 0.

**Raises**

- `StepNotFoundError`: `'no_such_step'`, `step_index` is not a step of `protocol`. Nothing is removed.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`StepNotFoundError`](#StepNotFoundError): `no_such_step`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.diagnostic_claim"></a>
### `ScopeSession.diagnostic_claim`

```python
def diagnostic_claim(self) -> Iterator[HeldClaim]
```

Marks: in-process.

Hold the scope for a diagnostic for the length of a `with` block.

A diagnostic -- a characterization, the support report's hardware
steps -- drives every axis, the LEDs and the camera directly. While
it holds the claim, a run or a recording start is refused, the
controls lock and the objective cannot change, exactly as during a
run. The claim is released when the block ends, including on a
raise, so no caller owns the release path. Before it is released,
the shown channel's stored settings go back on the camera, and on
its LED when lit.

A run the diagnostic lent its claim to (`start_autofocus(claim=...)`)
may still be live when the block ends -- a caller that raised
between starting it and waiting on it. The release waits for that
run to go idle first: its LED lease lives under this claim, and
releasing underneath a live run hands the scope to the next taker
mid-sweep. If the run is still live after the wait, this raises and
the claim is kept with the run, released when the run ends.

**Yields**

The held claim.

**Raises**

- `DiagnosticRefusedError`: `'exclusive_activity_running'`, a run, a recording, a home or another diagnostic holds the scope. Nothing was taken.
- `ControlSessionRefusedError`: `'control_session_held'`, a control session is held by someone else. Nothing was taken.
- `ClaimStillLentError`: `'claim_still_lent'`, at the end of a block that ended cleanly, a run under this claim was still live after the wait; the claim is released when the run ends. When the block raised, its own exception is raised and this is reported once instead. Still a `RuntimeError`.
- `CameraSettingRejected`: at the end of a block that ended cleanly, the camera did not take a shown channel's setting as it was put back: `'camera_rejected'`, it refused one or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; `'camera_read_failed'`, the camera's gain and exposure range could not be read, so none was sent. The claim is released. When the block raised, its own exception is raised and this is reported once instead.
- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, when it leaves as the settings are put back after a clean block. The claim is released. After a raised block this is reported once instead.

**Outcomes**

- [`DiagnosticRefusedError`](#DiagnosticRefusedError): `exclusive_activity_running`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ClaimStillLentError`](#ClaimStillLentError): `claim_still_lent`
- [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="ScopeSession.discard_pending_video"></a>
### `ScopeSession.discard_pending_video`

```python
def discard_pending_video(self) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/discard_pending_video`.  
Raises nothing.

Drop every video frame not yet written, a manual recording's and a run's.

For a close or any caller that will not wait on the video frames
`live_work` lists; each file is finished with the frames already
on disk.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.end_control"></a>
### `ScopeSession.end_control`

```python
def end_control(self, session_id: str) -> ControlSession
```

Route: `POST /api/v1/end_control`.

End the control session named by its id: its taker ends it, or the person at the scope.

The session ends at once, and the run or recording taken in it is
stopped: it unwinds under its own claim and holds the scope until it
has, as any stopped run does. A run or recording begun after it is
not stopped. A home or a diagnostic taken in it ends on its own. A
write of the session's already under way finishes whole, and no new
session is taken until it has. A request naming the ended session
is refused from now on.

**Args**

- `session_id`: The `id` the session was taken with.

**Returns**

The session ended.

**Raises**

- `ControlSessionRefusedError`: `'control_session_ended'`, no session is held, or the live one has another id.

**Outcomes by REST status**

- 422: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_ended`

<a id="ScopeSession.engineering_mode"></a>
### `ScopeSession.engineering_mode`

```python
engineering_mode: bool  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/engineering_mode`.  
Raises nothing.

Whether the session runs in engineering mode, as `create` began it
or `set_engineering_mode` last set it.

In engineering mode a saved still or run image on a scope with a
turret names the slot it was taken at, and the system metrics are
sampled more often unless the settings name an interval. A run reads
it once, when it is prepared; a still, when it is asked for.

<a id="ScopeSession.go_to_step"></a>
### `ScopeSession.go_to_step`

```python
def go_to_step(self, protocol: Protocol, step_index: int) -> None
```

Marks: in-process; enters: `lane_call`, `guarded_write`.

Go to step `step_index` of `protocol`; return once the camera holds the step's channel and the stage has arrived.

What `start_go_to_step` does, then the started operation's
`result()`: the step's channel goes on the camera while the stage
travels; see `start_go_to_step` for what going to a step does and
refuses. A refusal names `go_to_step`.

**Args**

- `protocol`: The protocol whose step is gone to.
- `step_index`: The step gone to, counted from 0.

**Raises**

- `StepNotFoundError`: as `start_go_to_step`. Nothing changes.
- `ProtocolRunRefusedError`: `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_reassigned'`, `'turret_slot_ambiguous'`, `'objective_not_mounted'` or `'values_out_of_range'`, as `start_go_to_step`. Nothing changes.
- `ArgumentRefusedError`: `'channel_unknown'` or `'gain_range_inverted'`, as `start_go_to_step`. Nothing changes.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, `'not_connected'` or `'exclusive_activity_running'`, as `start_go_to_step`. Nothing changes.
- `ConfigurationDefectError`: `'channels_unresolved'`, as `start_go_to_step`. Nothing changes.
- `CameraSettingRejected`: `'camera_read_failed'`, as `start_go_to_step`, and nothing changes; or the camera did not take a setting of the step's channel, `'camera_rejected'` or `'camera_no_answer'`, as `start_go_to_step`, and the moves started are stopped.
- `AxisStateUnknownError`: as `start_go_to_step`. Nothing changes.
- `PositionOutOfRangeError`: as `start_go_to_step`; any move already started is stopped, nothing else changes.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command, and any move already started is stopped; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `MotionAPI.start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first. The channel and the preview are the step's.
- `MotorStopFailedError`: a move already started could not be stopped, as `start_go_to_step`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread; call either form from a worker. Nothing was started.

**Outcomes**

- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `turret_objectives_unassigned`, `turret_slot_reassigned`, `turret_slot_ambiguous`, `objective_not_mounted`, `step_position_missing`, `values_out_of_range`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `not_on_this_scope`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`StepNotFoundError`](#StepNotFoundError): `no_such_step`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`, `gain_range_inverted`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`
- [`CameraSettingRejected`](#CameraSettingRejected): `camera_read_failed`, `camera_rejected`, `camera_no_answer`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.start_go_to_step"></a>
### `ScopeSession.start_go_to_step`

```python
def start_go_to_step(self, protocol: Protocol, step_index: int) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `guarded_write`.  
Route: `POST /api/v1/start_go_to_step`.

Start going to step `step_index` of `protocol` (the window's click on a step).

One task on the scope's IO lane: the axes are asked once whether
they know their position; the turret turns to the step's objective
and X, Y and Z are started towards the step together, on the
protocol's own plate, at the targets a run computes for the step;
the step's values go into its channel's live settings
as any channel write puts them, the channel acquiring as the step
does, so the channel and the step agree; its saved focus is left as
it is, where New starts the next protocol; and the step's LED preview is
applied -- its channel at its current when `protocol_led_on` is
set, every channel dark when not. It returns once that task has run,
before the stage arrives, with one `Operation` for the moves it
started, X and Y as one request (`MotionAPI.start_move_xy`) and
then Z: done once every one has ended, its `result()` returns None
when all arrived and raises the first that did not, in X, Y, Z
order, as `MotionAPI.start_move_z` says; its
`stop()` stops the moves still under way. `go_to_step` waits on
it. A caller that does not wait hears a fault on the way from the
motion monitor, which reports it. Only the axes this scope has
are moved: a manual scope moves nothing, does the rest and returns
an operation already done.

A repeat of the step this session last went to does everything but
the preview: a channel the person lit or put out in between stays as
they left it, and when
another channel was shown meanwhile the step's channel is shown again,
lit or dark as the shown channel was.

Once that task has run, the step's channel's stored settings go on
the camera before this returns, so a still asked after
it is taken at the step's settings. It waits on the camera lane, so
it is refused on the UI thread: call it from a worker.

**Args**

- `protocol`: The protocol whose step is gone to.
- `step_index`: The step gone to, counted from 0.

**Raises**

- `StepNotFoundError`: `step_index` is not a step of `protocol`. Nothing changes.
- `ProtocolRunRefusedError`: `'step_position_missing'`, the step has no position on an axis the scope drives. This scope cannot put the step's objective in the light path: on a turret scope `'turret_objectives_unassigned'`, no slot carries it, or `'turret_slot_reassigned'` or `'turret_slot_ambiguous'`, the slot the step meant is no longer one slot carrying it; without a turret `'objective_not_mounted'`, it is not the selected objective. `'values_out_of_range'`, a value the step would store in its channels is outside its channel setting's range, each named by column and bound. Nothing changes. A value past the hardware's limit is stored at the limit and told (`ValueClampedNotice`).
- `ArgumentRefusedError`: `'channel_unknown'`, the step's color is not a channel; `'gain_range_inverted'`, the step turns auto-gain on while the stored auto-gain range has its minimum gain above its maximum. Nothing changes.
- `ConfigurationDefectError`: `'channels_unresolved'`, this scope's channels could not be resolved. Nothing changes.
- `AxisStateUnknownError`: an axis the step moves does not know its position. Nothing changes.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope has no channel of the step's color; `'not_connected'`, this scope's motor controller or camera is not connected, or its LED controller is not and the step's preview would light; `'exclusive_activity_running'`, a run, a diagnostic or a home holds the scope, or a manual recording runs and the step's channel is not the shown one or its preview would light an LED not lit above 0 mA. Nothing changes.
- `PositionOutOfRangeError`: the step lies outside an axis's travel; any move already started is stopped, nothing else changes.
- `MoveFaultError`: `'driver_failed'`, the board did not take an axis's command, and any move already started is stopped; `'board_lost'`, the board is no longer connected; or the turret's move to the step's slot did not arrive and the turret is UNKNOWN, the motion monitor's `'stalled'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `MotionAPI.start_move_z`.
- `MoveStoppedError`: `'stopped'`, `'lid_open_mid_move'` or `'superseded'`, the turret's move to the step's slot was ended.
- `CameraSettingRejected`: `'camera_read_failed'`, the camera's gain and exposure range could not be read after its last readout change, naming the step's gain and exposure, and nothing changes; or the camera did not take a setting of the step's channel, `'camera_rejected'`, it refused one or its driver raised from the write (chained), or `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; the moves started are stopped, the channel and the preview the step's.
- `MotorStopFailedError`: a move already started could not be stopped: the board did not take the STOP, or the move did not settle after it.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread. Nothing was started.

Any other raise once the moves have started (the preview's LED
command among them) stops them first, by one STOP that withholds no
move asked before it, and the step is not counted as gone to: going
to it again shows its preview. Where another activity holds the
scope by then, or no STOP can be sent, nothing is sent and the
raise goes on as it is.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `turret_objectives_unassigned`, `turret_slot_reassigned`, `turret_slot_ambiguous`, `objective_not_mounted`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`StepNotFoundError`](#StepNotFoundError): `no_such_step`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `step_position_missing`, `values_out_of_range`; [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`, `gain_range_inverted`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`; [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`, `stalled`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`; [`CameraSettingRejected`](#CameraSettingRejected): `camera_read_failed`, `camera_rejected`, `camera_no_answer`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.held_by_other"></a>
### `ScopeSession.held_by_other`

```python
def held_by_other(self, run: Operation | None = None) -> bool
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/held_by_other`.  
Raises nothing.

Whether the scope is held by anything but `run`, the operation a run member returned.

What to check before offering a second run, while `run` itself
stays stoppable (`live_work` names what holds the scope). A held
control session holds it for every caller, its holder included, as
`controls_lock` counts one (`control` names it).

**Args**

- `run`: The operation a run member returned, whose own hold is not counted. None, the default, asks whether anything holds the scope at all.

<a id="ScopeSession.host_reading"></a>
### `ScopeSession.host_reading`

```python
host_reading: HostReading | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/host_reading`.  
Raises nothing.

This PC's resources as read over the session's startup; None until its startup motion has ended.

Read once a session, over the window from `create` to the end of
the first startup motion that ends as the motion's own (homed, a
reported failed home, a skip, STOP). `LowSystemResourcesNotice`
was told then when anything in it was past its line; a client that
connected afterwards reads it here, or in `status`.

<a id="ScopeSession.host_steady_ns"></a>
### `ScopeSession.host_steady_ns`

```python
def host_steady_ns(self) -> int
```

Marks: in-process.  
Raises nothing.

The host's steady time now, in nanoseconds.

The clock every steady stamp the scope takes is on, for an
in-process caller setting its own "now" against them.

<a id="ScopeSession.labware_id"></a>
### `ScopeSession.labware_id`

```python
labware_id: str  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/labware_id`.  
Raises nothing.

The current plate's catalog key, the one `select_labware` selected.

Its record is `scope.labware(labware_id)`.

<a id="ScopeSession.last_run"></a>
### `ScopeSession.last_run`

```python
def last_run(self) -> Operation[RunOutcome] | None
```

Route: `POST /api/v1/last_run`.  
Raises nothing.

The last run's operation, live or ended, whoever started it; None before any run.

Every `ProtocolRunner` start is a run: a scan, a protocol, a
composite, an autofocus, a z-stack. A client that learns of a run
from the `status` edges -- one the GUI, a script or the SDK
started -- reads it here. Over REST it answers the run's job id,
whoever started the run; a run that has already ended answers its
job with its outcome, so a short run is not missed. Its per-step
events go only to its starter.

A POST, not a read: it hands out a running call. A finished job a
client deleted answers 404 on its id.

<a id="ScopeSession.last_save_folder"></a>
### `ScopeSession.last_save_folder`

```python
last_save_folder: Path | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/last_save_folder`.  
Raises nothing.

The folder of the last file saved, whoever asked for the save.

A save is a still, a recording, a run's images or a post-processing
build's output, including what a build that failed part way did
write. The folder moves when the file lands, never when the work
starts, so work that wrote nothing leaves it where it was; the last
save to land wins. None before anything is saved.

<a id="ScopeSession.light_shown_channel"></a>
### `ScopeSession.light_shown_channel`

```python
def light_shown_channel(self, lit: bool) -> ShownChannel
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/light_shown_channel`.

Light the shown channel's LED at its stored current, or darken it,
then put its stored camera settings on the camera.

Every other LED is dark either way. A channel this unit gives no LED
has nothing to light, and stays dark. The camera is left on the
channel's stored settings (nothing is written when it holds them
already), unless no camera is connected.

**Args**

- `lit`: True lights the shown channel's LED at its stored current; False darkens it.

**Returns**

The shown channel now.

**Raises**

- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope has no shown channel; `'not_connected'`, naming the LED controller the light needs; or `'exclusive_activity_running'`, a run, a diagnostic or a home holds the scope, or `lit` is True while a manual recording runs and the channel's LED is not lit above 0 mA (a recording keeps the light it started under; nothing is changed). One lit above 0 mA is put at the stored current.
- `ConfigurationDefectError`: `'channels_unresolved'`, this scope's channels could not be resolved.
- `CameraSettingRejected`: the camera did not take a setting of the channel: `'camera_rejected'`, it refused one or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; `'camera_read_failed'`, the camera's gain and exposure range could not be read, so none was sent. Its LED is already lit or dark.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`, `activity_ended`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`; [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="ScopeSession.live_folder_listing"></a>
### `ScopeSession.live_folder_listing`

```python
def live_folder_listing(self, name: str = '.') -> tuple[LiveFolderEntry, ...]
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/live_folder_listing`.

What the folder `name` under the live folder holds, one level, sorted by name.

Each entry is named by its full name under the live folder,
`/`-separated on every host, so it is taken as it is by any path
parameter, a download and a further listing. An entry that is gone
by the time it is read -- a file a run renames into place, a link to
nothing -- is not listed. A
link that leads outside the live folder is listed as what it leads
to, and refused where its name is used, as `live_folder_path`
refuses it.

**Args**

- `name`: The folder listed, a name under the live folder as `live_folder_path` takes it; `'.'` (the default) lists the live folder itself.

**Raises**

- `LiveFolderPathRefusedError`: as `live_folder_path` raises it; `'path_not_found'`, `name` names nothing; `'not_a_folder'`, `name` is a file.

**Outcomes by REST status**

- 422: [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `path_not_found`, `not_a_folder`

<a id="ScopeSession.live_folder_path"></a>
### `ScopeSession.live_folder_path`

```python
def live_folder_path(self, name: str) -> Path
```

Marks: in-process; reads (changes nothing).

The absolute path that `name`, a name under the live folder, names.

A REST bridge passes every path a caller gives through this, so the
caller reaches the live folder and nothing beside it. A Python or GUI
caller passes any path straight to the member it calls. The live
folder is not created here: one that is missing is an unplugged drive
or a stale setting.

**Args**

- `name`: A path relative to the live folder, such as `ProtocolData/run1`.

**Raises**

- `LiveFolderPathRefusedError`: `'outside_live_folder'`, `name` is empty, absolute, carries a drive (`C:x`, `C:\x`) or a network share, is no file system's name (a NUL byte), or resolves outside the live folder through `..` or a link; `'capture_location_unusable'`, the live folder is missing or is not a folder.

**Outcomes**

- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `capture_location_unusable`, `outside_live_folder`

<a id="ScopeSession.live_work"></a>
### `ScopeSession.live_work`

```python
live_work: LiveWork  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

Everything the session is still doing, each piece from its owner.

What holds the scope (a run, a recording, a home, a diagnostic and
any run acting under its lent claim -- and a run starting or
unwinding with no holder yet or any more);
then what finishes after it lets go: a recording's file, a run's
video steps, a finished run's images and its post-run builds;
post-processing builds running and queued; a support report or logs
zip; a plugin's run, from its press to its end; a still
being taken and saved (`manual_capture`'s), a sum with the frames
it still has to take. Each item says how much it has left,
a build how far it has got, and a run's images the write that is
stuck, once one is. Read from any thread; its `lifecycle` is
`CLOSING` while the close runs and `CLOSED` once the session has
shut down. A wire client reads it in `status`.

<a id="ScopeSession.load_plugins"></a>
### `ScopeSession.load_plugins`

```python
def load_plugins(self) -> None
```

Marks: in-process.

Load the installed plugins and the built-ins into this session.

The host's one call to have plugins; a session it is never made on
has none. Each plugin's `register` is handed this session as its
ctx. A plugin that does not load is reported and the rest load;
nothing here raises for a plugin. Under `no_engineering` the
plugin named `etaluma_engineering` is left out, unreported, as if
not installed.
Call it once, after `create`.

**Raises**

- `AlreadyStartedError`: `'plugins_loaded'`, this session already loaded its plugins. Still a `RuntimeError`.

**Outcomes**

- [`AlreadyStartedError`](#AlreadyStartedError): `plugins_loaded`

<a id="ScopeSession.load_protocol"></a>
### `ScopeSession.load_protocol`

```python
def load_protocol(self, file_path: FilePath) -> Protocol
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/load_protocol`.

Load the protocol at `file_path` and put the scope on its plate.

A protocol's positions are stated against the plate it names, so it
is handed back only with the scope on that plate: the plate is
selected through `select_labware`, and a refused selection refuses
the load. On a scope with no XY stage there is no plate to be on; the
protocol and the scope both take "Center Plate".

Its contract is the plate. The protocol's period, duration and
per-channel settings are the protocol's own and are not applied to
anything else.

The protocol comes back with no unsaved changes, its file this one
(`Protocol.has_unsaved_changes`, `Protocol.file_path`).

**Args**

- `file_path`: The protocol file (`.tsv`) to read.

**Raises**

- `LiveFolderPathRefusedError`: `'path_not_found'`, nothing is at `file_path`; `'not_a_file'`, a folder is.
- `ProtocolNotLoadedError`: The file is there and cannot be read.
- `ProtocolFormatError`: The file is not a protocol LumaViewPro can take, or names a plate this installation's labware catalog does not have; refused before any protocol exists.
- `ProtocolRunRefusedError`: `'objective_not_mounted'`, `'objectives_require_turret'`, `'turret_objectives_unassigned'` or `'not_on_this_scope'`: the file holds a step this scope cannot perform; `'channel_unknown'`, a step names a channel no release has; `'values_out_of_range'`, its Layer Settings hold a value no channel setting takes; each the reason a run would give for the same file.
- `ConfigurationDefectError`: `'channels_unresolved'`, this scope's channels could not be resolved, so no step can run.
- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, as `select_labware`; the scope stays on the plate it had.

**Outcomes by REST status**

- 409: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `objective_not_mounted`, `turret_objectives_unassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `path_not_found`, `not_a_file`; [`ProtocolFormatError`](#ProtocolFormatError): `protocol_invalid`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `objectives_require_turret`, `not_on_this_scope`, `channel_unknown`, `values_out_of_range`
- 500: [`ProtocolNotLoadedError`](#ProtocolNotLoadedError): `protocol_not_loaded`; [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.load_user_settings"></a>
### `ScopeSession.load_user_settings`

```python
@staticmethod
def load_user_settings(source_path: FilePath) -> dict
```

Marks: in-process.

The user's configuration, as the GUI would configure a scope from it.

For a host with no GUI -- a script, a server -- to pass to
`create`: `create(ScopeSession.load_user_settings(root),
source_path=root, simulate=...)`, the settings and the scope from
one installation. Reading is its own call rather than a default of
`create` so a caller that meant to pass settings and forgot is
refused for the missing argument instead of quietly configured
from whatever is on disk. A process that has not started its logging
starts the log folder here; `lumascope.configure_logging(log_files=False)`
called first opens no file.

**Args**

- `source_path`: The installation folder whose settings are read: its `current.json` first, else its shipped `settings.json`. Each call prepares them afresh, so the dict is the caller's; a running session's values are its `setting`'s.

**Raises**

- `ArgumentRefusedError`: `'not_an_installation'`, `source_path` holds no `settings.json` template, whatever else it holds.
- `SettingsFileError`: the user's `current.json` is unusable.
- `InstallationFileError`: the installation's own `scopes.json`, whose channel vocabulary the settings are checked against, or its `settings.json` template, is missing or unusable.

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_an_installation`
- [`SettingsFileError`](#SettingsFileError): `settings_file_unreadable`
- [`InstallationFileError`](#InstallationFileError): `installation_file_unusable`

<a id="ScopeSession.make_logs_zip"></a>
### `ScopeSession.make_logs_zip`

```python
def make_logs_zip(
    self,
    *,
    output_dir: FilePath,
    on_progress: ProgressCallback | None = None,
) -> SupportReportSaved
```

Marks: in-process.

Zip the logs, the data folder, the settings the session runs on, the recent protocols and the video receipts.

Touches no hardware and does not hold the scope: it is for sending
the record of what already happened.

**Args**

- `output_dir`: The folder the ZIP is written into, made if it is missing. A host that writes where a person looks passes the user's desktop; the session chooses none.
- `on_progress`: Called with a percentage and what the zip is doing, from the thread it runs on.

**Returns**

Where the ZIP is, and the words that say where to send it.

**Raises**

- `LiveFolderPathRefusedError`: `'not_a_folder'`, a file is at `output_dir` or above it; refused before anything is made.
- `SupportReportNotSavedError`: no ZIP was saved; chained from the failure, whose words it carries.

**Outcomes**

- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `not_a_folder`
- [`SupportReportNotSavedError`](#SupportReportNotSavedError): `support_report_not_saved`

<a id="ScopeSession.start_make_logs_zip"></a>
### `ScopeSession.start_make_logs_zip`

```python
def start_make_logs_zip(
    self,
    *,
    output_dir: FilePath,
    on_progress: ProgressCallback | None = None,
) -> Operation[SupportReportSaved]
```

Route: `POST /api/v1/start_make_logs_zip`.

Start `make_logs_zip` without waiting for it; returns its `Operation`.

The same zip, on the diagnostics lane; the operation is done with
what `make_logs_zip` would have returned or raised. A zip has no
stop: once started it runs to its end.

**Args**

- `output_dir`: As for `make_logs_zip`.
- `on_progress`: As for `make_logs_zip`.

**Raises**

- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started. Every refusal and failure `make_logs_zip` raises, the operation raises.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.make_support_report"></a>
### `ScopeSession.make_support_report`

```python
def make_support_report(
    self,
    *,
    output_dir: FilePath,
    include_bandwidth_test: bool = False,
    on_progress: ProgressCallback | None = None,
) -> SupportReportSaved
```

Marks: in-process.

Make the full Tech Support Report: the boards, the motors, the camera and the files.

Blocks for minutes. The hardware steps hold the scope for a
diagnostic, so a run cannot start under a homing or a fan sweep; a
report started while a run holds the scope skips those steps and
says so in the ZIP. What the hardware answers when a step fails is
written into the ZIP; the report does not stop for it.

**Args**

- `include_bandwidth_test`: Also time the camera's frame delivery (adds minutes).
- `output_dir`: The folder the ZIP is written into, made if it is missing. A host that writes where a person looks passes the user's desktop; the session chooses none.
- `on_progress`: Called with a percentage and what the report is doing, from the thread the report runs on.

**Returns**

Where the ZIP is, and the words that say where to send it.

**Raises**

- `LiveFolderPathRefusedError`: `'not_a_folder'`, a file is at `output_dir` or above it; refused before anything is made.
- `SupportReportNotSavedError`: no ZIP was saved; chained from the failure, whose words it carries: a failure that is not the hardware's answer, such as the data folder's copy.

**Outcomes**

- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `not_a_folder`
- [`SupportReportNotSavedError`](#SupportReportNotSavedError): `support_report_not_saved`

<a id="ScopeSession.start_make_support_report"></a>
### `ScopeSession.start_make_support_report`

```python
def start_make_support_report(
    self,
    *,
    output_dir: FilePath,
    include_bandwidth_test: bool = False,
    on_progress: ProgressCallback | None = None,
) -> Operation[SupportReportSaved]
```

Route: `POST /api/v1/start_make_support_report`.

Start `make_support_report` without waiting for it; returns its `Operation`.

The same report, on the diagnostics lane, so a Stop never waits
behind it; the operation is done with what `make_support_report`
would have returned or raised. A report has no stop: once started it
runs to its end, a step the hardware fails written into the ZIP.

**Args**

- `output_dir`: As for `make_support_report`.
- `include_bandwidth_test`: As for `make_support_report`.
- `on_progress`: As for `make_support_report`.

**Raises**

- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started. Every refusal and failure `make_support_report` raises, the operation raises.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.model_at_next_start"></a>
### `ScopeSession.model_at_next_start`

```python
model_at_next_start: str | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/model_at_next_start`.  
Raises nothing.

The model this scope's next start runs as, when it is not the one running, else None.

On a scope that takes its model from the selection (a Classic FX2),
what `select_model` saved waits for the next bring-up, so until
then the scope runs as one model and the settings name another. A
scope whose board names its model runs as the board's at every
start (`ChannelIdentity.model_named_by_board`), so there it is
None whatever is saved. A caller shows this rather than comparing
the models itself.

<a id="ScopeSession.new_protocol"></a>
### `ScopeSession.new_protocol`

```python
def new_protocol(
    self,
    *,
    tiling: str = '1x1',
    use_zstacking: bool = False,
    period_s: float | None = None,
    duration_s: float | None = None,
) -> Protocol
```

Route: `POST /api/v1/new_protocol`.

Build a protocol from this session's settings (the window's New).

One step per acquiring channel at every well of the session's labware,
at the current objective, tiled and z-stacked as asked. The build
is refused when no channel acquires, rather than answering an empty
protocol; a labware with no wells still gives an empty protocol,
which `add_step` fills at the current position.

**Args**

- `tiling`: The tile grid at each well, a grid the installation's tiling catalog offers, such as `'3x3'`; `'1x1'` (the default) is one tile.
- `use_zstacking`: Stack each step through the stored z-stack (the setting `zstack`); False takes one plane.
- `period_s`: The protocol's period, in seconds; None is the stored default's.
- `duration_s`: The protocol's duration, in seconds; 0 is one scan, and None is the stored default's.

**Raises**

- `ProtocolRunRefusedError`: `'no_acquiring_channel'`, no channel acquires; `'tiling_unknown'`, a grid this installation does not offer; `'overlap_out_of_range'`, the stored tile overlap outside 0 to 50; `'tiles_outside_travel'`, a tile past the X or Y travel; `'zstack_not_configured'`, a z-stack with no extent; `'positions_unreachable'`, a grid on a scope with no X/Y motor or a z-stack on one with no Z motor; `'zslices_outside_travel'`, a slice past the Z travel.
- `ObjectiveUnknownError`: the objective in the light path is unknown, so the config cannot be assembled: `'slot_unknown'`, `'slot_unassigned'` or `'not_in_catalog'` on a turret scope; `'none_selected'` with no turret, no person has confirmed the objective.
- `ProtocolScheduleRefusedError`: `period_s` or `duration_s` is one no protocol can run.
- `AxisStateUnknownError`: an acquiring channel has no saved focus, so its steps would save the current Z, and Z does not know its position. Reported once.
- `AxisMovingError`: `'axis_moving'`, Z is moving, so the current Z is a place it is passing through. Nothing is built.

**Outcomes by REST status**

- 409: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `no_acquiring_channel`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`AxisMovingError`](#AxisMovingError): `axis_moving`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `tiling_unknown`, `overlap_out_of_range`, `tiles_outside_travel`, `zstack_not_configured`, `positions_unreachable`, `zslices_outside_travel`; [`ProtocolScheduleRefusedError`](#ProtocolScheduleRefusedError): `schedule_not_runnable`

<a id="ScopeSession.objective_id"></a>
### `ScopeSession.objective_id`

```python
objective_id: str  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/objective_id`.

The active objective's catalog key.

On a turret scope it is the assignment of the slot in the light path;
on a turretless scope, the one `select_objective` selected, once a
person has confirmed it. A display reads it as a state through
`scope.runtime_state.optics_status`.

**Raises**

- `ObjectiveUnknownError`: `'slot_unknown'`, the turret is in no known slot; `'slot_unassigned'`, the slot in the light path has no objective assigned; `'not_in_catalog'`, its assignment is not in the catalog; `'none_selected'`, with no turret, no person has confirmed the selected objective.

**Outcomes by REST status**

- 409: [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`

<a id="ScopeSession.objective_question"></a>
### `ScopeSession.objective_question`

```python
objective_question: ObjectiveQuestion | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/objective_question`.

The question to ask a person before a capture can be stamped with an objective, or None when none is owed.

Owed when no person has confirmed the objective for this scope's
light path, or the turret slot in the light path has no objective.
Withheld (None) with no hardware, while settings are provisional,
while an activity holds the scope, or while another client holds
the control session: an answer would be refused or lost, so ask
again when that ends. Answer through
`confirm_objective(question.proposed, slot=question.turret_slot)`.

**Raises**

- `ObjectiveUnknownError`: `'slot_unknown'`, the objective is not confirmed for this light path and the turret model's slot is unknown -- there is no slot to answer for until the turret is homed or moved.

**Outcomes by REST status**

- 409: [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`

<a id="ScopeSession.plate_position"></a>
### `ScopeSession.plate_position`

```python
plate_position: PlateLocation  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/plate_position`.

The stage's position in plate coordinates, on the session's labware.

Where the stage is held: what a bookmark or a step records.

**Returns**

Where the scope is on the plate: X and Y in mm, Z in um.

**Raises**

- `AxisStateUnknownError`: `'position_unknown'`, an axis the scope has does not know its position (before a home, after a lost reference, while it homes), so there is no position to convert. Raised, not reported.
- `AxisMovingError`: `'axis_moving'`, an axis is moving, so its number is a place it is passing through.
- `HardwareCommandRefusedError`: `'not_connected'`, the model's motor controller is not connected.

**Outcomes by REST status**

- 409: [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`AxisMovingError`](#AxisMovingError): `axis_moving`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="ScopeSession.plugin_api_level"></a>
### `ScopeSession.plugin_api_level`

```python
plugin_api_level: int  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/plugin_api_level`.  
Raises nothing.

The plugin API level, an integer that rises with each addition a plugin may rely on.

Each level's additions: [plugin-api-levels.md](plugin-api-levels.md).

<a id="ScopeSession.plugin_health"></a>
### `ScopeSession.plugin_health`

```python
plugin_health: PluginHealth | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/plugin_health`.  
Raises nothing.

The loaded plugins, the ones that did not load, and their runtime errors.

None on a session whose host never asked for plugins (`load_plugins`).

<a id="ScopeSession.plugin_run_in_flight"></a>
### `ScopeSession.plugin_run_in_flight`

```python
def plugin_run_in_flight(self) -> Iterator[None]
```

Marks: in-process.  
Raises nothing.

Count a plugin's run as live work from entry to exit, entered and left on any threads.

For a plugin whose run starts on one thread and ends on a worker it
starts: entered at the press, before the worker, and left as the
worker ends, so `live_work` names the run
across the gap before its own claim and after it -- a confirmation
asked first, the worker's end. A run that holds a claim takes it as
it always did; this holds no claim and refuses nothing, and the
close waits for it as for any live work, after the plugins are told
to stop.

<a id="ScopeSession.plugins"></a>
### `ScopeSession.plugins`

```python
plugins: PluginRegistry | None  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

The plugin contract: the namespaces a plugin registers into, as `ctx.plugins`.

None until the host asks for plugins (`load_plugins`).

<a id="ScopeSession.point_steps_at_turret_slot"></a>
### `ScopeSession.point_steps_at_turret_slot`

```python
def point_steps_at_turret_slot(
    self,
    protocol: Protocol,
    objective_id: str,
    slot: int,
) -> tuple[int, ...]
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/point_steps_at_turret_slot`.

Answer `objective_id`'s turret slot question: its steps now record `slot`.

Points exactly the steps `turret_slot_questions` names for
`objective_id`; every other step keeps its slot. Returns
the indexes of the steps pointed, which are empty when no question names it.

**Args**

- `protocol`: The protocol whose steps are pointed.
- `objective_id`: The objective the question is about, as `turret_slot_questions` names it.
- `slot`: The turret slot its steps record; it holds `objective_id` now.

**Raises**

- `HardwareCommandRefusedError`: `'axis_absent'`, the scope has no turret, said before `slot` is judged. Nothing is changed.
- `ArgumentRefusedError`: `'slot_not_holding_objective'`, `slot` does not hold `objective_id` now (`offered`: the slots that do). Nothing is changed.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`; [`ArgumentRefusedError`](#ArgumentRefusedError): `slot_not_holding_objective`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.protocol_runner"></a>
### `ScopeSession.protocol_runner`

```python
def protocol_runner(self) -> ProtocolRunner
```

Route: `POST /api/v1/protocol_runner`.  
Raises nothing.

The session's run starter: its members start a scan, a protocol, a composite, an autofocus or a z-stack.

`start_single_scan`, `start_protocol`, `start_composite`,
`start_autofocus`, `start_autofocus_all_steps` and
`start_zstack`. Every call answers the same runner. Over REST it
answers a handle (`{"handle": ..., "type": "ProtocolRunner"}`),
whose members are its routes, such as
`/api/v1/handles/ProtocolRunner/{handle_id}/start_protocol`; a POST
because it hands out a handle.

<a id="ScopeSession.protocol_size_advisory"></a>
### `ScopeSession.protocol_size_advisory`

```python
def protocol_size_advisory(self, protocol: Protocol) -> ProtocolSizeAdvisory | None
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/protocol_size_advisory`.  
Raises nothing.

Warn before a protocol of more than 10,000 steps: its size for one scan and for the full run.

Sized from the session's settings at the camera's frame size and
depth now, a video step at the frame-rate limit, else at the rate
the camera is delivering now, as a run's start sizes it.

**Args**

- `protocol`: The protocol sized.

**Returns**

A `ProtocolSizeAdvisory`, or None for 10,000 steps or fewer. Advisory only: a run too large for its disk is refused at its start (`'disk_space_insufficient'`).

<a id="ScopeSession.put_live_folder_file"></a>
### `ScopeSession.put_live_folder_file`

```python
def put_live_folder_file(self, name: str, data: bytes) -> Path
```

Marks: in-process.

Write `data` as a new file under the live folder: a wire client's upload.

A file already there is refused, so an upload never replaces a file
a capture wrote. On the wire it is `PUT /api/v1/files/<name>`, the
body the file's bytes; a Python caller writes its own files.

**Args**

- `name`: The new file's name under the live folder, as `live_folder_path` takes it; the folders on its way are made.
- `data`: The file's bytes.

**Returns**

The file written.

**Raises**

- `LiveFolderPathRefusedError`: `'outside_live_folder'` and `'capture_location_unusable'`, as `live_folder_path` raises them; `'file_exists'`, a file is already at the name; `'not_a_folder'`, a file is where one of its folders would be.
- `LiveFolderFileNotWrittenError`: The disk refused the write; nothing is left at the name.

**Outcomes**

- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `capture_location_unusable`, `outside_live_folder`, `file_exists`, `not_a_folder`
- [`LiveFolderFileNotWrittenError`](#LiveFolderFileNotWrittenError): `live_folder_file_not_written`

<a id="ScopeSession.remove_outcome_listener"></a>
### `ScopeSession.remove_outcome_listener`

```python
def remove_outcome_listener(self, listener: Callable[[Notification], None]) -> None
```

Marks: in-process.  
Raises nothing.

Stop `listener` hearing outcomes; a listener never added is a no-op.

**Args**

- `listener`: The callable `add_outcome_listener` (or `create`'s `outcome_listener`) registered.

<a id="ScopeSession.remove_settings_listener"></a>
### `ScopeSession.remove_settings_listener`

```python
def remove_settings_listener(self, listener: Callable[[tuple[str, ...]], None]) -> None
```

Marks: in-process.  
Raises nothing.

Stop telling `listener`; a listener never added is a no-op.

**Args**

- `listener`: The callable `add_settings_listener` registered.

<a id="ScopeSession.remove_shown_channel_listener"></a>
### `ScopeSession.remove_shown_channel_listener`

```python
def remove_shown_channel_listener(self, listener: Callable[[str, bool], None]) -> None
```

Marks: in-process.  
Raises nothing.

Stop telling `listener`; a listener never added is a no-op.

**Args**

- `listener`: The callable `add_shown_channel_listener` registered.

<a id="ScopeSession.remove_status_listener"></a>
### `ScopeSession.remove_status_listener`

```python
def remove_status_listener(self, listener: Callable[[], None]) -> None
```

Marks: in-process.  
Raises nothing.

Stop telling `listener` of run-state transitions; a listener never added is a no-op.

**Args**

- `listener`: The callable `add_status_listener` registered.

<a id="ScopeSession.rename_step"></a>
### `ScopeSession.rename_step`

```python
def rename_step(self, protocol: Protocol, step_index: int, name: str) -> str
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/rename_step`.

Give step `step_index` of `protocol` the label `name`; returns its new name.

**Args**

- `protocol`: The protocol whose step is renamed.
- `step_index`: The step renamed, counted from 0.
- `name`: The step's new label; it holds at least one letter, digit, dash or underscore.

**Raises**

- `StepNotFoundError`: `'no_such_step'`, `step_index` is not a step of `protocol`. The step keeps its name.
- `StepEditRefusedError`: `'step_value_refused'`, `name` has no letter, digit, dash or underscore. The step keeps its name.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`StepNotFoundError`](#StepNotFoundError): `no_such_step`; [`StepEditRefusedError`](#StepEditRefusedError): `step_value_refused`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.renew_control"></a>
### `ScopeSession.renew_control`

```python
def renew_control(self, session_id: str) -> None
```

Route: `POST /api/v1/renew_control`.  
Raises nothing.

Renew the control session named by its id, so it does not go silent (`take_control`).

Every call in the session renews it; this renews it without one. The
REST server renews it for every request that names it, a job poll
included. An id that names no live session renews nothing.

**Args**

- `session_id`: The `id` the session was taken with.

<a id="ScopeSession.retire_set_aside_settings"></a>
### `ScopeSession.retire_set_aside_settings`

```python
def retire_set_aside_settings(self) -> Path | None
```

Route: `POST /api/v1/retire_set_aside_settings`.

Resolve the provisional-settings state: retire the file set aside.

The settings are provisional while
`bring_up_record.settings_set_aside` is not None: the user's
current.json could not be used and no one has decided its fate, so
accepted writes are kept in memory and not saved
(`SettingsNotSavedNotice`).

Moves the unusable current.json aside (renamed, never deleted --
it is the user's only copy) so a fresh one can take its place,
and clears the provisional state, so the session saves again: at
its next accepted write, and at its close. Call only
after a human has chosen to start over. Returns the retired
path, or None when nothing was provisional.

**Raises**

- `SettingsFileNotReplacedError`: the rejected file could not be moved aside. The settings stay provisional, so the question can be answered again.

**Outcomes by REST status**

- 500: [`SettingsFileNotReplacedError`](#SettingsFileNotReplacedError): `settings_file_not_replaced`

<a id="ScopeSession.run_application_session"></a>
### `ScopeSession.run_application_session`

```python
def run_application_session(
    self,
    *,
    disable_homing: bool = False,
    home_fn: Callable[[HomeTarget], object] | None = None,
    turret_fn: Callable[[int], object] | None = None,
) -> None
```

Marks: in-process.

Run the standard startup motion, and wait for it.

`start_application_session`, waited for: returns when the startup
motion has ended and the scope is free, and raises what its
operation would.

**Args**

- `disable_homing`: If True, issue no startup motion at all.
- `home_fn`: Callable taking a `HomeTarget` that homes it and raises as `MotionAPI.home` does; the startup motion hands it `HomeTarget.ALL`. Defaults to the motion API's home that puts nothing back.
- `turret_fn`: Callable taking a turret slot. Defaults to the motion API.

**Raises**

- `BlockingCallRefusedError`: `'blocking_on_worker'`, called from an executor's worker. The motion runs on the diagnostics worker and waits on the io lane, so a worker waiting for it can be waiting on itself; `start_application_session` is the form a worker uses. Still a `RuntimeError`. `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_application_session` too. Nothing was started.
- `HardwareCommandRefusedError`: `'home_in_flight'` or `'exclusive_activity_running'`, as `start_application_session`; nothing was taken. `'scope_disconnected'`, the scope shut down before or during the startup motion.
- `SessionClosingError`: `'session_closing'`, as `start_application_session`.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `home_in_flight`, `exclusive_activity_running`, `scope_disconnected`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `blocking_on_worker`, `wait_on_ui_thread`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.save_bookmark"></a>
### `ScopeSession.save_bookmark`

```python
def save_bookmark(self, axes: Iterable[StageAxis]) -> PlateLocation
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/save_bookmark`.

Save where the stage is on `axes` as the bookmark (the window's bookmark buttons).

X and Y are stored in plate millimeters on the selected plate, Z in
micrometers: the frame the go-to-bookmark moves read them in.

**Args**

- `axes`: The axes saved, each `'X'`, `'Y'` or `'Z'`; an axis not named keeps its stored bookmark.

**Returns**

The values stored, as `bookmark` reads them; an axis not in `axes` is None.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, a name in `axes` that is not X, Y or Z. Nothing is written.
- `AxisStateUnknownError`: `'position_unknown'`, an axis it reads does not know its position, so the number it reports is not one to save: the axes in `axes`, X and Y together. Nothing is written.
- `AxisMovingError`: `'axis_moving'`, an axis it reads is moving, so its number is a place it is passing through: the axes in `axes`, X and Y together. Nothing is written.
- `HardwareCommandRefusedError`: `'not_connected'` -- the motor controller is not connected; `'axis_absent'` -- this scope has no motor for an axis in `axes`, so there is no place on it to save. Nothing is written.

**Outcomes by REST status**

- 409: [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.save_protocol"></a>
### `ScopeSession.save_protocol`

```python
def save_protocol(self, protocol: Protocol, file_path: FilePath) -> Path
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/save_protocol`.

Write a protocol to a file, with this session's Layer Settings.

The block holds each channel set to acquire an image or a video, with
the values its controls hold now; loading the file puts them back
(the window's Load).
What the GUI opens at its next start-up is not changed: a
script's scratch save is not the person's protocol.

The protocol then has no unsaved changes, its file is this one, and
its Layer Settings are the block written (`Protocol.has_unsaved_changes`,
`Protocol.file_path`, `Protocol.channel_settings`), so a run's copy
of the file and a load of it read what was saved.

**Args**

- `protocol`: The protocol whose steps are written.
- `file_path`: The file written, exactly as given: it ends in `.tsv` (in any case), and nothing is added to it.

**Returns**

The path written; a missing folder is made.

**Raises**

- `LiveFolderPathRefusedError`: `'not_a_file'`, a folder is at `file_path`; `'wrong_extension'`, its name does not end in `.tsv`; `'not_a_folder'`, a file is where its folder would be. Nothing is written.
- `ProtocolNotSavedError`: The file could not be written; a file already at the path is unchanged.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `not_a_file`, `wrong_extension`, `not_a_folder`
- 500: [`ProtocolNotSavedError`](#ProtocolNotSavedError): `protocol_not_saved`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.scale_bar_enabled"></a>
### `ScopeSession.scale_bar_enabled`

```python
scale_bar_enabled: bool  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scale_bar_enabled`.  
Raises nothing.

Whether captured images are drawn with the scale bar, as `set_scale_bar_enabled` set it.

<a id="ScopeSession.select_labware"></a>
### `ScopeSession.select_labware`

```python
def select_labware(self, labware_id: str) -> bool
```

Marks: sets [`labware_id`](#ScopeSession.labware_id); enters: `guarded_write`.  
Route: `PUT /api/v1/labware_id`; it answers [`labware_id`](#ScopeSession.labware_id) as read after the write, not what this member returns.

Make `labware_id` the current plate. Returns whether it changed.

The plate the settings name, which the scope reads.

The name is stored in the catalog's spelling: a plate renamed
since a protocol or settings file named it is accepted under the old
name and written under the key, so the settings store never carries
a spelling the catalog lacks, and whether the plate changed is
decided on the key rather than on how it was spelled.

On a scope with no XY stage the one plate is Center Plate: another
plate's wells are places it cannot move between, and a protocol made
on one would image one field under every well's name.

**Args**

- `labware_id`: The plate's name in the labware catalog, or a name the plate was known by before a rename.

**Raises**

- `CatalogNameRefusedError`: `'labware_unknown'`, the labware catalog has no plate by that name. Nothing is written.
- `HardwareCommandRefusedError`: `'axis_absent'`, this scope has no XY stage and `labware_id` is not Center Plate (`missing` is `MissingPart(Part.XY_STAGE)`). A run, a diagnostic or a recording holds the scope and `labware_id` is not the plate in place (`'exclusive_activity_running'`): each states its positions against the plate it started with. Nothing is written.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `labware_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.select_model"></a>
### `ScopeSession.select_model`

```python
def select_model(self, model: str) -> None
```

Marks: sets [`selected_model`](#ScopeSession.selected_model); enters: `guarded_write`.  
Route: `PUT /api/v1/selected_model`; it answers [`selected_model`](#ScopeSession.selected_model) as read after the write, not what this member returns.

Save the operator's scope model, for a scope that does not report its own.

The running scope is not changed. A scope whose motor board does
not name its model (a Classic FX2) is brought up as the selection at
its next start. A scope whose board names its model
(`ChannelIdentity.model_named_by_board`) runs as the board's model
at every start, so no selection applies to it and none is taken
there; the saved one stays as it was.

A model that is not the one running is reported as a
`ScopeModelDeferredNotice`, `'scope_model_deferred'`, so every
client hears that it applies at the next start.

**Args**

- `model`: A model the release's catalog lists.

**Raises**

- `CatalogNameRefusedError`: `'model_unknown'`, the scope's catalog does not list `model`; nothing is saved.
- `SettingRefusedError`: `'model_named_by_board'`, this scope's board names its own model; nothing is saved.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `model_unknown`; [`SettingRefusedError`](#SettingRefusedError): `model_named_by_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.select_objective"></a>
### `ScopeSession.select_objective`

```python
def select_objective(self, objective_id: str) -> bool
```

Marks: in-process; sets [`objective_id`](#ScopeSession.objective_id); enters: `lane_call`, `guarded_write`.

Make `objective_id` the active objective. Returns whether it changed.

The one writer of the active objective for every host. With no
turret, the selected objective is the `objective_id` setting, which
the scope reads. On a turret scope the active objective is the
assignment of the slot in the light path, so picking one turns the
turret to the one slot holding it (`move_turret`, Z parked and
restored) and waits for it; which glass is in which slot is
`assign_turret_objective`'s, and a pick writes no slot. The resolved
optics are recorded by the scope's runtime state the next time the
objective is read, before any capture stamps it. Picking the
objective already active is a no-op.

**Args**

- `objective_id`: The objective's catalog key.

**Raises**

- `CatalogNameRefusedError`: `'objective_not_in_catalog'`, `objective_id` is not exactly a catalog key. The refusal lands before any write or move.
- `ArgumentRefusedError`: On a turret scope, `'objective_in_several_slots'`, two or more slots hold `objective_id` (`offered`: the slots), or `'turret_objectives_unassigned'`, none does (`offered`: what the slots hold; assign it and ask again). Nothing is moved.
- `HardwareCommandRefusedError`: A run, a diagnostic or a recording holds the scope (`'exclusive_activity_running'`), nothing written or moved; or the turret move's own refusal, `'not_connected'` or `'axis_absent'`, nothing moved.
- `AxisStateUnknownError`: The turret has not been homed.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or the Z park, the turret move or the Z restore did not arrive and its axis is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `MotionAPI.start_move_z`. The slot is unknown afterwards.
- `MoveStoppedError`: `'stopped'`, `'lid_open_mid_move'` or `'superseded'`, the Z park, the turret move or the Z restore was ended; the slot is unknown afterwards.

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `turret_objectives_unassigned`, `objective_in_several_slots`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`CatalogNameRefusedError`](#CatalogNameRefusedError): `objective_not_in_catalog`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.start_select_objective"></a>
### `ScopeSession.start_select_objective`

```python
def start_select_objective(self, objective_id: str) -> Operation[bool]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_submit`, `guarded_write`.  
Route: `POST /api/v1/start_select_objective`.

Start the pick `select_objective` makes, without waiting for the turret; returns its `Operation`.

For a caller that must not block for a turret change, such as a
UI thread.
Every refusal `select_objective` makes is made before this
returns. On a turret scope the operation is the turret change
(`MotionAPI.start_move_turret`), done with True once it has
ended, or with its raise; its `stop()` is the change's. Picking
the objective already active, or picking on a scope with no turret,
is done when this returns, with what `select_objective` returns.

**Args**

- `objective_id`: The objective's catalog key.

**Returns**

The pick's `Operation`: its `result()` is whether the active objective changed, or raises as `move_turret` does -- `AxisStateUnknownError`, `MoveFaultError`, `MoveStoppedError` -- the slot unknown afterwards.

**Raises**

- `CatalogNameRefusedError`: `'objective_not_in_catalog'`, as `select_objective`.
- `ArgumentRefusedError`: `'objective_in_several_slots'` or `'turret_objectives_unassigned'`, as `select_objective`. Nothing is moved.
- `HardwareCommandRefusedError`: A run, a diagnostic, a home or a recording holds the scope (`'exclusive_activity_running'`), nothing written or moved; or `'not_connected'` or `'axis_absent'`, as `MotionAPI.start_move_turret`.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`ArgumentRefusedError`](#ArgumentRefusedError): `turret_objectives_unassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `objective_not_in_catalog`; [`ArgumentRefusedError`](#ArgumentRefusedError): `objective_in_several_slots`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.selected_model"></a>
### `ScopeSession.selected_model`

```python
selected_model: str  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/selected_model`.  
Raises nothing.

The saved scope model: the one `select_model` saved.

A scope that does not report its own model is brought up as it at
its next start; a scope whose board names its model runs as the
board's at every start, refuses a selection, and leaves this as it
was saved. The running
scope's model is `scope.channel_identity.model`; whether a start
will change it is `model_at_next_start`.

<a id="ScopeSession.set_channel_settings"></a>
### `ScopeSession.set_channel_settings`

```python
def set_channel_settings(
    self,
    channel: str,
    *,
    acquire: AcquireMode | None = NOT_THIS_FIELD,
    illumination_ma: float = NOT_THIS_FIELD,
    gain_db: float = NOT_THIS_FIELD,
    auto_gain: bool = NOT_THIS_FIELD,
    exposure_ms: float = NOT_THIS_FIELD,
    false_color: bool = NOT_THIS_FIELD,
    frames_summed: int = NOT_THIS_FIELD,
    focus_z_um: float | None = NOT_THIS_FIELD,
    autofocus: bool = NOT_THIS_FIELD,
    display_color: str | None = NOT_THIS_FIELD,
    composite_brightness_threshold_pct: float = NOT_THIS_FIELD,
    video_duration_s: float = NOT_THIS_FIELD,
    stim_enabled: bool = NOT_THIS_FIELD,
    stim_illumination_ma: float = NOT_THIS_FIELD,
    stim_frequency_hz: float = NOT_THIS_FIELD,
    stim_pulse_width_ms: float = NOT_THIS_FIELD,
    stim_pulse_count: int = NOT_THIS_FIELD,
) -> ChannelSettings
```

Marks: sets [`channel_settings`](#ScopeSession.channel_settings); enters: `lane_call`, `guarded_write`.  
Route: `PUT /api/v1/channel_settings`; it answers [`channel_settings`](#ScopeSession.channel_settings) as read after the write, not what this member returns.

Write any of `channel`'s settings, judged whole: all of them are stored, or none.

Each field named is written; a field left out is left as it is, and
None is a value (`acquire` None stops the channel acquiring,
`focus_z_um` None clears the saved focus, `display_color` None
shows the catalog's color). On the wire a key left out is a
field not written, and null is the value.

Every field is judged before any is stored: its range, Z's travel
for a focus, and the stored auto-gain range for auto-gain turned on.
A gain or exposure past the attached camera's range, a current above
the LED board's maximum, or a sum above 100 is then set at the limit,
stored so, and told once (`ValueClampedNotice`). Then, for the shown
channel, the camera takes the gain, exposure and auto-gain, and an
illumination goes on its lit LED, before anything is stored, so a
value the camera or the LED refuses is not stored and the earlier
one stays. `auto_gain` False named with a gain or an exposure
means those values, the loop off; named alone, it keeps what the
loop reached (the lock, read by `channel_auto_gain_lock`).
Setting a channel to acquire stops it stimulating. While a run or a
diagnostic holds the scope the values are stored only and put on at
its end; while a home holds it, a value the shown channel's camera
or LED would take is refused.

**Args**

- `channel`: The channel written.
- `acquire`: What the channel captures; None, nothing.
- `illumination_ma`: The LED current, in mA.
- `gain_db`: The camera gain, in dB.
- `auto_gain`: The camera's auto-gain is on.
- `exposure_ms`: The camera exposure, in ms.
- `false_color`: The channel's image is false-colored.
- `frames_summed`: How many frames a capture sums, at least 1; above 100 it is set at 100.
- `focus_z_um`: The Z saved as the channel's focus, in micrometers; None clears it.
- `autofocus`: A step of the channel autofocuses.
- `display_color`: The channel's color as `'#rrggbb'`; None, the catalog's.
- `composite_brightness_threshold_pct`: The brightness, as a percentage of full scale, below which the channel's pixels add nothing to a composite.
- `video_duration_s`: How long a video step of the channel records, in s.
- `stim_enabled`: The channel stimulates.
- `stim_illumination_ma`: The stimulation's LED current, in mA.
- `stim_frequency_hz`: The stimulation's pulse rate, in Hz.
- `stim_pulse_width_ms`: Each stimulation pulse's length, in ms.
- `stim_pulse_count`: How many pulses a stimulation gives.

**Returns**

The channel's settings as stored once the write is done, the lock's values and the focus as Z stores it among them.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel; `'gain_range_inverted'`, `auto_gain` True while the stored auto-gain range has its minimum gain above its maximum.
- `SettingRefusedError`: `'not_offered'`, a field this channel does not carry (stimulation on a channel that does not stimulate); `'wrong_kind'` or `'out_of_range'`, a value its setting does not take, a focus that is not finite among them. The sentence names the field as it was passed (`Ex405's composite_brightness_threshold_pct`); `path` is the setting's (`Ex405.composite_brightness_threshold`).
- `ConfigurationDefectError`: `'channels_unresolved'`, this scope's channels could not be resolved.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope does not have `channel` and the write sets it to acquire, turns its auto-gain on or saves its focus; `'exclusive_activity_running'`, as described above, or the write is the shown channel's illumination, its LED is lit at 0 mA, the value is above 0 mA, and a manual recording runs (a recording keeps the light it started under). Nothing is stored.
- `CameraSettingRejected`: the shown channel's camera did not take its gain, exposure or auto-gain, `'camera_rejected'`, it refused one or its driver raised from the write (chained), or `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; or `'camera_read_failed'`, a gain or exposure, on any channel, while the camera's gain and exposure range is unread, naming them, none sent. Nothing is stored.
- `ProtocolRunRefusedError`: `'positions_unreachable'`, a focus on a scope with no Z axis.
- `PositionOutOfRangeError`: a focus outside Z's travel.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`, `gain_range_inverted`; [`SettingRefusedError`](#SettingRefusedError): `not_offered`, `wrong_kind`, `out_of_range`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`, `activity_ended`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `positions_unreachable`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`; [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.set_engineering_mode"></a>
### `ScopeSession.set_engineering_mode`

```python
def set_engineering_mode(self, enabled: bool) -> None
```

Marks: sets [`engineering_mode`](#ScopeSession.engineering_mode); enters: `guarded_write`.  
Route: `PUT /api/v1/engineering_mode`; it answers [`engineering_mode`](#ScopeSession.engineering_mode) as read after the write, not what this member returns.

Turn engineering mode on or off.

A plugin may turn it on when the host loads plugins. A run already
prepared keeps the mode it was prepared with.

**Args**

- `enabled`: True turns engineering mode on, False off.

**Raises**

- `ControlSessionRefusedError`: `'control_session_held'`, a control session is held by someone else. Nothing is written.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.set_live_folder"></a>
### `ScopeSession.set_live_folder`

```python
def set_live_folder(self, folder: FilePath) -> None
```

Marks: in-process.

Make `folder` the live folder, where captures and runs are saved.

Stored in `live_folder` as a load stores it, as text.

**Args**

- `folder`: The folder's path, as text or a path object; one given relative to the installation is made absolute, and the folder is created.

**Raises**

- `SettingRefusedError`: `'out_of_range'`, `folder` is a string no file system can name (a NUL byte), or a folder that cannot be created (a file in the way, no permission, a drive that is not there). Nothing is written.

**Outcomes**

- [`SettingRefusedError`](#SettingRefusedError): `out_of_range`

<a id="ScopeSession.set_protocol_capture_root"></a>
### `ScopeSession.set_protocol_capture_root`

```python
def set_protocol_capture_root(self, protocol: Protocol, root: str) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/set_protocol_capture_root`.  
Raises nothing.

Give `protocol` the capture root that prefixes its runs' file names.

**Args**

- `protocol`: The protocol given the root.
- `root`: The capture root, kept as given; a run's saved file names begin with it, made safe for a file name.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.set_protocol_labware"></a>
### `ScopeSession.set_protocol_labware`

```python
def set_protocol_labware(self, protocol: Protocol, labware_id: str) -> str
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/set_protocol_labware`.

Put `protocol` on the plate `labware_id`; returns the key it took.

The protocol's plate only: the scope's is `select_labware`'s. On a
scope with no XY stage the protocol takes Center Plate.

**Args**

- `protocol`: The protocol put on the plate.
- `labware_id`: The plate's name in the labware catalog.

**Raises**

- `CatalogNameRefusedError`: `'labware_unknown'`, `labware_id` is not a plate the catalog has. The protocol keeps its plate.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `labware_unknown`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.set_protocol_schedule"></a>
### `ScopeSession.set_protocol_schedule`

```python
def set_protocol_schedule(
    self,
    protocol: Protocol,
    *,
    period_s: float,
    duration_s: float,
) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/set_protocol_schedule`.

Set `protocol`'s period and duration, in seconds; 0 for both is one scan.

**Args**

- `protocol`: The protocol rescheduled.
- `period_s`: The time from one scan's start to the next, in seconds.
- `duration_s`: How long the protocol runs, in seconds.

**Raises**

- `ProtocolScheduleRefusedError`: either cannot be run; the protocol keeps the schedule it had.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolScheduleRefusedError`](#ProtocolScheduleRefusedError): `schedule_not_runnable`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.set_scale_bar_enabled"></a>
### `ScopeSession.set_scale_bar_enabled`

```python
def set_scale_bar_enabled(self, enabled: bool) -> None
```

Marks: sets [`scale_bar_enabled`](#ScopeSession.scale_bar_enabled); enters: `guarded_write`.  
Route: `PUT /api/v1/scale_bar_enabled`; it answers [`scale_bar_enabled`](#ScopeSession.scale_bar_enabled) as read after the write, not what this member returns.

Draw the scale bar on captured images, or stop, and store it.

Stored in `scale_bar.enabled`, which each capture reads.

**Args**

- `enabled`: True draws the scale bar on captured images; False does not.

**Raises**

- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, a run, a diagnostic, a home or a recording holds the scope and `enabled` is not the setting now: each is captured under the setting it started with. Nothing is written.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.set_step_autofocus"></a>
### `ScopeSession.set_step_autofocus`

```python
def set_step_autofocus(
    self,
    protocol: Protocol,
    *,
    enabled: bool,
    step_index: int | None = None,
) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/set_step_autofocus`.

Turn autofocus on or off for step `step_index` of `protocol`, or for every step.

A slice of a z-stack is set with every slice of its channel in that
stack: a stack is focused once, and the found focus is placed on its
channel's reference slice whichever slices were set.

**Args**

- `protocol`: The protocol whose steps are set.
- `enabled`: True turns autofocus on, False off.
- `step_index`: The step set, counted from 0; None (the default) sets every step.

**Raises**

- `StepNotFoundError`: `step_index` is not a step of `protocol`. Nothing changes.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`StepNotFoundError`](#StepNotFoundError): `no_such_step`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.set_ui_dispatcher"></a>
### `ScopeSession.set_ui_dispatcher`

```python
@staticmethod
def set_ui_dispatcher(dispatcher: UiDispatcher | None) -> None
```

Marks: in-process.

Set how the process hands a callback to its UI thread.

A process has one UI thread, so this is one setting for the process,
not for a session: every lane's completion callback, every run
delivery and every listener the GUI marshals reads it at the moment
it dispatches, whichever session or scope it belongs to. A GUI host
sets it once, before it builds a session; a host with no UI thread
(a script, a REST server) never sets it. Callbacks still waiting for
the UI thread go to the new dispatcher in their order, or with None
run here, each raise reported.

**Args**

- `dispatcher`: What hands each callback to the UI thread: `dispatcher.thread` is the thread `schedule` delivers on, and on that thread a waiting form (`ProtocolRunner.run_protocol` and the rest), or `Operation.result()` or `Operation.exception()` on an operation not yet done, is refused (`BlockingCallRefusedError`, `'wait_on_ui_thread'`), since what it waits for is delivered there. None (the default) calls each callback directly on the thread that dispatches it, and a callback's raise is reported rather than raised.

**Raises**

- `BlockingCallRefusedError`: `'swap_in_delivery'`, called from a callback the dispatcher is delivering, since the swap waits for that delivery to finish.

**Outcomes**

- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `swap_in_delivery`

<a id="ScopeSession.setting"></a>
### `ScopeSession.setting`

```python
def setting(self, path: str) -> SettingValue
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/setting`.

A copy of one setting, named by its dotted path: `'jpg_quality'`, `'video.max_fps'`.

Never a value part-way through a write; a copy, so changing it
changes no setting (`update_settings` and the Session's members
do). The value is the stored one, in the
store's own shape: `setting('stage_offset')` is `{'x': x_um, 'y': y_um}`
in um.

A setting a member changes is read there:
`setting('binning')` is refused for
`scope.camera.binning`, `setting('objective_id')` for
`objective_id`, `setting('bookmark')` for `bookmark`,
`setting('BF.gain_db')` for `channel_settings`. A block read
holds the stored copy of any such setting inside it:
`setting('scale_bar')` answers the `enabled` that
`setting('scale_bar.enabled')` refuses. The live folder and the
protocol file, which only the host moves, are read here.

**Args**

- `path`: The setting's dotted path, each segment a key one level down the settings.

**Raises**

- `ArgumentRefusedError`: `'not_a_setting'`, the settings have no value at `path`; `'has_member'`, the setting at or above `path` has its own read, named in `member`: its setter's, or the read of the action that stores it (`bookmark`, `objective_question`).

**Outcomes by REST status**

- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_setting`, `has_member`

<a id="ScopeSession.settings_snapshot"></a>
### `ScopeSession.settings_snapshot`

```python
settings_snapshot: dict  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

A deep copy of the settings dict, taken under the lock.

A worker thread takes one of these at task entry and reads from it
for the rest of the task, rather than reading a dict another
thread may be part-way through rewriting. In-process: a wire client
reads a setting by its path, through `setting`.

`objective_id` is the active objective the runtime state answers:
on a turret scope, the slot's in the light path, or None while that
is unknown (`objective_id` itself raises then). Every other value
is the stored one, a setting a member changes included, as a worker
that took the copy saw the store.

<a id="ScopeSession.show_channel"></a>
### `ScopeSession.show_channel`

```python
def show_channel(self, channel: str) -> ShownChannel
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/show_channel`.

Show `channel`: every other LED dark, `channel` lit at its stored
current if the shown channel was lit, then its camera settings, or
none with no camera connected.

The one way the shown channel changes outside a run; a run's steps
and `go_to_step` move it too. A refusal of the request (the
channel, the LED controller, a recording, a control session) is
decided before any LED is turned off, so it leaves the LEDs as they
were; what the camera, or a run or home that takes the scope, answers
comes after the LEDs are shown. A channel this unit gives no LED is
shown with every LED dark.

**Args**

- `channel`: The channel shown.

**Returns**

The shown channel now.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope has no `channel`; `'not_connected'`, naming the LED controller the light needs, or the camera when it leaves during the call; or `'exclusive_activity_running'`, a run, a diagnostic or a home holds the scope, or a manual recording runs and `channel` is not the shown one, or its LED would be lit from dark or 0 mA (a recording keeps one channel and the light it started under; nothing is changed).
- `ConfigurationDefectError`: `'channels_unresolved'`, this scope's channels could not be resolved.
- `CameraSettingRejected`: the camera did not take a setting of the channel: `'camera_rejected'`, it refused one or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; `'camera_read_failed'`, the camera's gain and exposure range could not be read, so none was sent. Its LEDs are already shown.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`, `activity_ended`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`; [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="ScopeSession.shown_channel"></a>
### `ScopeSession.shown_channel`

```python
shown_channel: ShownChannel  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/shown_channel`.  
Raises nothing.

The channel the scope shows: its channel, and whether its LED is lit.

Whether it is lit is the LED store's answer at this read, whoever lit
or darkened it.

<a id="ScopeSession.shutdown"></a>
### `ScopeSession.shutdown`

```python
def shutdown(self) -> None
```

Marks: in-process.

Finish what the session is doing, then tear down everything it constructed.

First the close: from its first step nothing new takes the scope (a
run, a recording, a home or a diagnostic asked for meanwhile, or
still taking the scope once it has finished, raises
`SessionClosingError`); plugins unload, so a plugin's own work
stops through the `unregister(ctx)` its module may define, and
metrics stop; the live run is
stopped (its ending `aborted` / `shutdown`) and a live recording
is stopped. Then it waits, without a time limit, until
`live_work` lists nothing: the run's writes and post-run builds,
the recording's file, post-processing builds running or queued, a
support report, a still. `discard_pending_video` is the escape from
waiting on video frames, and any client may call it meanwhile. A
finished run's file writer judged stuck (its `live_work` item's
`stuck_write`) is recovered by the close itself, its unwritten
images given up on, counted and reported. While it waits the close
logs what it waits for.

Then the settings are saved once, the LEDs turned off, motion
stopped, and the scope disconnected; the outcome listeners are
removed last.

Callable from any thread, a run's `run_ended` handler included.
One close runs: a call on another thread while it runs waits for it
and returns; a call after it is a logged no-op; a call from inside
the close returns at once; a call that raised part-way can be called
again.

**Raises**

- `ScopeDisconnectError`: a part of the scope did not shut down cleanly; every teardown step has still run, and a second call completes.

**Outcomes**

- [`ScopeDisconnectError`](#ScopeDisconnectError): `disconnect_failed`

<a id="ScopeSession.something_to_stop"></a>
### `ScopeSession.something_to_stop`

```python
something_to_stop: bool  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

Whether `MotionAPI.stop_motion` has anything to stop now (the window's STOP lights on it).

True while anything holds the scope -- a run, a home, a diagnostic,
a manual recording -- or a run is starting or unwinding with no
holder; while any axis or the turret moves or homes; and while any
axis's position is unknown on a connected motor board, since the
API cannot then say the stage is at rest. False otherwise: while
the only work under way is work STOP does not stop (a finished
run's files, a build, a still), and with the motor board lost and
nothing running, when a press would only be refused. A wire client
reads it in `status`.

<a id="ScopeSession.source_path"></a>
### `ScopeSession.source_path`

```python
source_path: Path  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

The data folder this session runs on: its scope's, never a copy.

<a id="ScopeSession.start_application_session"></a>
### `ScopeSession.start_application_session`

```python
def start_application_session(
    self,
    *,
    disable_homing: bool = False,
    home_fn: Callable[[HomeTarget], object] | None = None,
    turret_fn: Callable[[int], object] | None = None,
) -> Operation[None]
```

Marks: in-process; stopped by [`Operation.stop`](#Operation.stop).

Start the standard startup motion without waiting for it; returns its `Operation`.

The motion, in order:

1. home every axis (`MotionAPI.home`): Z, T, X, Y, each the board
   has; a Z-only board homes Z alone.

2. on a scope with a turret (`scope.capabilities.has_turret`),
   move T to position 1; the active objective is then slot 1's
   assignment.

3. on the simulator, place the stage at its sample plane.

The scope is the startup's from before this returns until the motion
ends, as it is a home's: every other request, from any client, is
refused naming the home, and the controls lock. So a turret pick made
meanwhile is refused rather than undone by step 2. Asked under a live
taking, the motion is that activity's work and takes nothing. The
claim is released before the operation is done, so a caller told
the motion has ended finds the scope free. Its `stop()` is
`stop_motion` while the motion drives, refused `'home_not_stoppable'`
while the home drives on a board that cannot stop one -- the home
runs to its end and nothing after it moves -- and nothing once the
motion has ended.

A failed home is reported as an outcome (`add_outcome_listener`
hears it) and ends the motion without the turret move -- an absolute
move against a reference the home did not establish; the operation
settles with None.

`disable_homing=True` skips every step: no startup motion on any
axis. The turret is left where it is, like the stage axes, in no
known slot -- positioning it without a home would be an absolute
move against a reference the caller asked not to establish. The
skip is logged, and no outcome is told.

A scope whose model has no motor board (`scope.motion_expected`
False) has nothing to home, so it issues no startup motion either;
nor does one whose motor board bring-up recorded as missing, which
bring-up's own report has already named. A skip takes nothing.

The operation, a skip's as well, is done only once the session's
host reading (`host_reading`) is kept, so a caller told the motion
has ended reads it.

**Args**

- `disable_homing`: If True, issue no startup motion at all.
- `home_fn`: Callable taking a `HomeTarget` that homes it and raises as `MotionAPI.home` does; the startup motion hands it `HomeTarget.ALL`. Defaults to the motion API's home that puts nothing back.
- `turret_fn`: Callable taking a turret slot. Defaults to the motion API.

**Raises**

- `HardwareCommandRefusedError`: `'home_in_flight'` or `'exclusive_activity_running'`: something already holds the scope. Nothing was taken.
- `SessionClosingError`: `'session_closing'`, the session's close has begun, so its diagnostics lane takes no motion and no skip. Nothing was started.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `home_in_flight`, `exclusive_activity_running`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.start_go_to_bookmark"></a>
### `ScopeSession.start_go_to_bookmark`

```python
def start_go_to_bookmark(self, axes: Iterable[StageAxis]) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/start_go_to_bookmark`.

Start `axes` moving to the bookmark; return the started moves (the window's go-to-bookmark buttons).

Reads `bookmark` for the axes given, as `save_bookmark` wrote
them: X and Y in mm on the selected plate (`start_move_to_plate`,
the axes given on one lane task), Z in um (`start_move_z`).

**Args**

- `axes`: The axes moved, each `'X'`, `'Y'` or `'Z'`; an axis not named is left where it is.

**Returns**

One `Operation` for the moves started, done once every one is.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, a name in `axes` that is not X, Y or Z. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'lid_open_before_motion'` or `'monitor_ended'`, as `MotionAPI.start_move_to_plate`. Nothing was driven.
- `PositionOutOfRangeError`: The bookmark is outside what this stage can reach. Any move already started is stopped.
- `AxisStateUnknownError`: An axis given does not know its position. Any move already started is stopped.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; `'board_lost'`, the board is no longer connected. Any move already started is stopped first, by one STOP that withholds no move asked before it, and waited on until it settles.
- `MotorStopFailedError`: a move already started could not be stopped: the board did not take the STOP, or the move did not settle after it.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="ScopeSession.start_go_to_channel_focus"></a>
### `ScopeSession.start_go_to_channel_focus`

```python
def start_go_to_channel_focus(self, channel: str) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/start_go_to_channel_focus`.

Start Z moving to `channel`'s saved focus; return the started move (the window's Go To Focus).

Reads the focus `channel_settings` answers as `focus_z_um` and
moves Z there (`MotionAPI.start_move_z`). A channel whose focus
was never saved has no height to go to: a step built for it takes
the current Z instead.

**Args**

- `channel`: The channel whose focus Z moves to.

**Returns**

The started move, as `MotionAPI.start_move_z` returns it.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel. Nothing was driven.
- `FocusNotSavedError`: `'focus_not_saved'`, no focus was ever saved for `channel`. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'position_unread'` or `'monitor_ended'`, as `MotionAPI.start_move_z`. Nothing was driven.
- `PositionOutOfRangeError`: The focus is outside Z's travel. Nothing was driven.
- `AxisStateUnknownError`: Z does not know its position. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take the command; `'board_lost'`, the board is no longer connected.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`FocusNotSavedError`](#FocusNotSavedError): `focus_not_saved`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="ScopeSession.status"></a>
### `ScopeSession.status`

```python
status: Status  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/status`.  
Raises nothing.

What the scope is doing: its work, its axes and its camera, in one read.

The read a client makes first and polls as its health check. Each
field comes from its owner, one after another rather than under one
lock (`Status`); no field does serial I/O. The parts not connected
now are `Lumascope.unconnected_parts`; what bring-up found of each,
`bring_up_record`.

<a id="ScopeSession.take_back_control"></a>
### `ScopeSession.take_back_control`

```python
def take_back_control(self) -> ControlSession | None
```

Marks: in-process.  
Raises nothing.

End whatever control session is held, and stop the run or recording taken in it, as `end_control`.

For the person at the scope, who holds no id (the window's Take
back control). Kept off the wire: a client ends only the session
whose id it was told.

**Returns**

The session ended, or None when none was held.

<a id="ScopeSession.take_control"></a>
### `ScopeSession.take_control`

```python
def take_control(self, name: str) -> str
```

Route: `POST /api/v1/take_control`.

Take the one control session: from now on only work in it writes to the scope.

While it is held every other caller's write -- a lane command, a
setting, a file, a run, a recording, a home, a diagnostic -- is
refused, the display preferences aside; a stop never is. Work in the
session is a call made inside `acting_in_control` with its id, or
a REST request naming it. Taken only while nothing of anyone else's
is under way, so no one's work is ever put under a client's control:
no other session, no run, recording, home or diagnostic, no setting
or file being written, and no run or recording that has ended still
finishing its files.

A session ends when its holder goes silent. Once 180 s pass with no
call in it, no request naming it (`renew_control`) and nothing it
started -- a
move, a run, a recording, any operation -- still running, the next
caller it would refuse, or the next take, ends it instead, and its
holder's next call is refused `'control_session_ended'`. Nothing
ends it while no one else asks. A holder that waits longer between
calls renews it.

**Args**

- `name`: What the person at the scope is told holds it.

**Returns**

The session's id, told to its taker and to no one else: what a call in the session names, and what ends it. `control` reads the session without it.

**Raises**

- `ControlSessionRefusedError`: `'control_session_held'`, another session is held; `'exclusive_activity_running'`, a run, a recording, a home or a diagnostic holds the scope; `'write_in_flight'`, a setting or a file is being written. Work still finishing after it let the scope go answers as it does elsewhere: a run still ending, or a recording closing its file, `'exclusive_activity_running'`, naming it; a finished run's images or video, `'files_writing'`, or `'files_writing_stalled'` with the writer's recovery, as a run's start is told; a build on the post-processing lane, which a capture in the session would overlap, `'post_processing_running'`. Nothing was taken.
- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`, `exclusive_activity_running`, `write_in_flight`, `files_writing`, `files_writing_stalled`, `post_processing_running`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.tiling_config"></a>
### `ScopeSession.tiling_config`

```python
tiling_config: TilingConfig  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/tiling_config`.  
Raises nothing.

The tiling grids this installation offers: the scope's copy, read at bring-up.

What a caller needs to choose a grid: `available` lists the
labels `new_protocol` and `apply_tiling` accept, and
`default` is the one to preselect; `Protocol.tiling` names
the grid a protocol's steps already carry, or says they carry more
than one. Read once with the
installation's other catalogs, so a tiling.json edited while the
program runs is seen at the next start, and every protocol is built
against the same grids. The record is frozen: a caller cannot change
the grids a session offers.

<a id="ScopeSession.turret_objective"></a>
### `ScopeSession.turret_objective`

```python
def turret_objective(self, slot: int) -> str | None
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/turret_objective`.

The objective bound to the turret's `slot`, or None while it holds none.

What `assign_turret_objective` bound; the active objective is the
slot's in the light path (`objective_id`).

**Args**

- `slot`: The turret slot read, 1-4.

**Raises**

- `HardwareCommandRefusedError`: `'axis_absent'`, the scope has no turret, said before `slot` is judged.
- `PositionOutOfRangeError`: `slot` is not a slot number 1-4.

**Outcomes by REST status**

- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`

<a id="ScopeSession.turret_slot_questions"></a>
### `ScopeSession.turret_slot_questions`

```python
def turret_slot_questions(self, protocol: Protocol) -> list[TurretSlotQuestion]
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/turret_slot_questions`.  
Raises nothing.

What to ask about `protocol`'s turret slots: one question per objective, or none.

A step that cannot say which slot it means is one whose objective is
in two or more slots and that recorded none, or whose recorded slot
now holds another objective. Each is refused by a run and by going
to it until `point_steps_at_turret_slot` answers its question.
LumaViewPro asks when a protocol is opened. Empty on a scope with no
turret, and for steps whose objective no slot holds, which a load
and a run refuse as `turret_objectives_unassigned`.

**Args**

- `protocol`: The protocol whose steps are read.

<a id="ScopeSession.unload_plugins"></a>
### `ScopeSession.unload_plugins`

```python
def unload_plugins(self) -> None
```

Marks: in-process.  
Raises nothing.

Unload each loaded plugin, last loaded first.

Its frame listener is removed from the camera, then the
`unregister(ctx)` its module may define is called for its own
cleanup (docs/plugin-tutorial.md).

A host whose close has to stop plugin work before anything else --
the GUI's, before it stops runs and saves settings -- calls this
first; `shutdown` calls it as its first step for every other host.
A second call, and a call on a session with no plugins, does
nothing. A plugin's own failure is logged and the rest unload.

<a id="ScopeSession.update_settings"></a>
### `ScopeSession.update_settings`

```python
def update_settings(self, path: str, value: SettingValue) -> None
```

Marks: enters: `lane_call`, `guarded_write`.  
Route: `POST /api/v1/update_settings`.

Write one setting, named by its dotted path: `'video.max_fps'`, `'zstack.range'`.

The one write to the live settings for any caller, on any thread;
a setting is read by `setting`, or by its own member where it has
one. A write that skips this can tear a read taken concurrently,
and takes none of the checks below.

A setting that has its own member -- the objective, the plate, the
image mode, every setting of a channel (`set_channel_settings`),
the live folder, ... -- is changed only through that member, which checks it against the
scope or changes another setting with it; the refusal names the
member. A setting that decides how the next start reaches the scope
or the machine -- the REST server and its key, the start mode, the
profilers and debugging switches -- is read only from the
installation's settings file, so no caller can reconfigure the scope
it drives. A block (`'video'`) is not written whole: each of its
settings has a path.

**Args**

- `path`: The setting's dotted path, each segment a key one level down the settings.
- `value`: The value stored, of the setting's kind and within its range.

**Raises**

- `SettingRefusedError`: `'has_member'`, `path` is owned by a member (named by its path from the session: `scope.camera.set_frame_size` for the camera's); `'host_only'`, its member is not on the wire, so only the application hosting the scope changes it (`live_folder`, `protocol.filepath`), the member named in `member` when it is published, in-process; `'installation_only'`, it is set only by the installation; `'not_a_setting'`, it is not a setting; `'block'`, it names a block; `'wrong_kind'`, `value` is not the setting's kind; `'out_of_range'`, it is outside its range (a `protocol.period` or `protocol.duration` no protocol can run among them). Nothing is written.
- `ConfigurationDefectError`: `'channels_unresolved'`, the write is an auto-gain bound the shown channel's camera takes and this scope's channels could not be resolved. Nothing is stored, and the camera is not changed.
- `ArgumentRefusedError`: `'gain_range_inverted'`, the write is an auto-gain bound the shown channel's camera takes and leaves the minimum gain above the maximum. Nothing is stored, and the camera keeps its arm.
- `CameraSettingRejected`: the shown channel's camera did not take the auto-gain bound: `'camera_rejected'`, it refused it or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; `'camera_read_failed'`, the camera's range, which the arm's exposure ceiling is held to, could not be read, so nothing was sent. Nothing is stored.
- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, a home holds the scope and the shown channel's camera would take the write. Nothing is stored.

A numpy scalar in `value`, at any depth, is stored as the Python
value it holds.

While the shown channel is on auto-gain, a write to the auto-gain
bounds goes on the camera before it is stored, so a bound the camera
refuses is not stored; while a run or a diagnostic holds the scope
it is stored only, and the activity's end puts the shown channel on;
while a home holds the scope it is refused. Such a write waits on
the camera lane, so a caller on
the UI thread hands it to a worker. Each auto-gain bound is stored
alone; a minimum left above the maximum is refused when auto-gain is
armed with them (`ArgumentRefusedError`, `'gain_range_inverted'`),
so this write refuses it while the shown channel is on auto-gain,
and stores it otherwise, to be judged at the next arm.
The log level and the autofocus score log (`'logging.*'`) take
effect as they are written.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`SettingRefusedError`](#SettingRefusedError): `has_member`, `host_only`, `installation_only`, `not_a_setting`, `block`, `wrong_kind`, `out_of_range`; [`ArgumentRefusedError`](#ArgumentRefusedError): `gain_range_inverted`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `channels_unresolved`; [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.update_step"></a>
### `ScopeSession.update_step`

```python
def update_step(
    self,
    protocol: Protocol,
    step_index: int,
    *,
    channel: str,
    label: str | None = None,
) -> str
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/update_step`.

Rewrite a step of `protocol` from this session's settings and live position.

The entry point a caller with no GUI uses to do what Update Step
does: step `step_index` takes `channel`'s settings, the live stage
position on the protocol's plate and the current objective. The
protocols API performs the update, reads the objective, and refuses
it when the position or the objective is unknown; this composes its
other inputs from the session the same way `add_step` does.

Returns the step's name after the update.

**Args**

- `protocol`: The protocol whose step is rewritten.
- `step_index`: The step rewritten, counted from 0.
- `channel`: The channel whose settings the step takes.
- `label`: The step's new label; None (the default) keeps its label.

**Raises**

- `AxisMovingError`: `'axis_moving'`, an axis is moving, so the live position is a place it is passing through. The step is unchanged.
- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel.
- `HardwareCommandRefusedError`: `'not_on_this_scope'`, this scope has no `channel`. Nothing is changed on either.
- `ObjectiveUnknownError`: the objective in the light path is unknown, as `add_step` raises it (`'slot_unassigned'`, the turret's current slot has no objective). The step is unchanged.
- `ProtocolRunRefusedError`: `'position_unknown'`, an axis does not know its position; `'no_acquiring_channel'`, `channel` is not set to acquire; `'channel_already_in_add'`, `channel` is already taken by another step made by the same `add_step` call: steps added together are one composite, one image per channel. The step is unchanged.
- `StepEditRefusedError`: `'step_value_refused'`, the step is a slice of a z-stack and `channel` is not its channel: a slice's place in its stack is measured from its channel's reference slice. The step is unchanged.
- `StepNotFoundError`: `'no_such_step'`, `step_index` is not a step of `protocol`, judged before anything else.

**Outcomes by REST status**

- 409: [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unassigned`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `position_unknown`, `no_acquiring_channel`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `channel_already_in_add`; [`StepEditRefusedError`](#StepEditRefusedError): `step_value_refused`; [`StepNotFoundError`](#StepNotFoundError): `no_such_step`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ScopeSession.user_settings_file"></a>
### `ScopeSession.user_settings_file`

```python
@staticmethod
def user_settings_file(source_path: FilePath) -> str
```

Marks: in-process.  
Raises nothing.

The file the installation at `source_path` keeps its user configuration in.

For a host that saves accepted writes, to pass to `create`:
`create(settings, source_path=root,
settings_file=ScopeSession.user_settings_file(root))`, as the GUI
and the REST server do. `load_user_settings` reads this file
first. Nothing is read or created here.

**Args**

- `source_path`: The installation folder, as `create` and `load_user_settings` take it.

<a id="ManualCaptureController"></a>
## `lumascope.ManualCaptureController`

Reached through `session.manual_capture`; on the wire, `/api/v1/manual_capture/`.  
Held in: [`ScopeSession.manual_capture`](#ScopeSession.manual_capture).

One still at a time, captured on the camera lane and saved.

| Member | Summary |
|---|---|
| [`start_save_still`](#ManualCaptureController.start_save_still) | Take one still and save it into the live folder; returns at once with its operation (`ScopeSession.capture_still` hands back the array instead). |

<a id="ManualCaptureController.start_save_still"></a>
### `ManualCaptureController.start_save_still`

```python
def start_save_still(
    self,
    *,
    bullseye: bool = False,
    crosshairs: bool = False,
    events: RunEvents | None = None,
) -> Operation[tuple[SavedStill, ...]]
```

Marks: enters: `lane_submit`.  
Route: `POST /api/v1/manual_capture/start_save_still`.

Take one still and save it into the live folder; returns at once with its operation (`ScopeSession.capture_still` hands back the array instead).

The still is named for the shown channel (`session.show_channel`),
read as its frame is taken, and refused while another LED is lit. The
camera holds that channel's stored settings for the frame and after
it; after a raw camera write it keeps the written values, and the
frame's record says no channel was held. The file is rendered in
false color when that channel's stored `false_color` is on, gray
when it is off -- how the file is rendered, never what it says was
imaged. In the session's engineering mode the name carries the turret
slot.

**Args**

- `bullseye`: Also save a copy with the bullseye color map.
- `crosshairs`: Also save a copy with the center crosshairs. With either overlay, one extra file is written, from the same frame, beside the unmarked one.
- `events`: The still sends `frame_captured` alone, once its unmarked file is written: the frame as the file got it, a sum when summing, read-only, with its sum count, its depth and the channel it was named for; on the camera lane, which waits for it, so it must not block. A handler's raise is reported once and fails nothing. None for none.

**Returns**

An `Operation` whose result is a `SavedStill` per file written, the unmarked file first: its file and the instrument's record of it. A still has no stop: `stop()` does nothing.

**Raises**

- `HardwareCommandRefusedError`: `'capture_in_flight'`, an earlier still has not finished; the call raises it. The operation raises `'not_connected'`, the camera is absent or was removed during the still; `'camera_not_streaming'`, its feed is stopped; `'other_led_lit'`, an LED other than the shown channel's is lit before the frame or lit it, and nothing is saved; `'exclusive_activity_running'`, a run took the scope while the still was queued behind other camera work, or a recording runs and the camera would have to change channels for the still (nothing is written, and the recording is unchanged); `'scope_disconnected'`, the scope disconnected before the still started.
- `ObjectiveUnknownError`: no one can say which objective is in the light path, so the still would carry no scale: on a turret scope `'slot_unknown'`, `'slot_unassigned'` or `'not_in_catalog'`, the slot in the light path is not known, has no objective, or has one the catalog lacks; without a turret `'none_selected'`, no objective has been confirmed. Nothing is captured; the operation raises it, never the call. Also `'slot_unknown'` when a turret change begins as the frame is taken: the frame is not saved.
- `LiveFolderPathRefusedError`: `'capture_location_unusable'`, the live folder cannot take the still; the operation raises it, never the call.
- `CaptureFailedError`: no frame passed, with the capture's own reason (`ScopeSession.capture_still`): `'no_frame'`, `'deadline_expired'`, `'no_fresh_frame'`, `'chunk_rejected'` or `'record_read_failed'`; the operation raises it, never the call.
- `LaneCallStillRunningError`: `'call_overran'`, the still has not finished within the bound a capture and its write are given, or `'lane_closed'`, the scope disconnected while it ran: the still may yet be taken and saved, its file logged when it is, and a second still is refused until then (the `HardwareCommandRefusedError` above); the operation raises it, never the call.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `capture_in_flight`, `camera_not_streaming`, `other_led_lit`, `exclusive_activity_running`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `capture_location_unusable`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CaptureFailedError`](#CaptureFailedError): `no_frame`, `deadline_expired`, `no_fresh_frame`, `chunk_rejected`, `record_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="ManualRecordingController"></a>
## `lumascope.ManualRecordingController`

Reached through `session.manual_recording`; on the wire, `/api/v1/manual_recording/`.  
Held in: [`ScopeSession.manual_recording`](#ScopeSession.manual_recording).

The manual recording: start it, stop it, and read how far its saving has got; one at a time.

| Member | Summary |
|---|---|
| [`elapsed_s`](#ManualRecordingController.elapsed_s) | Seconds since the recording started; 0.0 when idle. |
| [`is_draining`](#ManualRecordingController.is_draining) | True while frames already taken are still being written, after the recording has stopped taking them. |
| [`is_recording`](#ManualRecordingController.is_recording) | True from `start` until the recording stops taking frames. |
| [`pending_writes`](#ManualRecordingController.pending_writes) | Frames taken but not yet on disk. |
| [`recording_dir`](#ManualRecordingController.recording_dir) | The active (or last) recording's output folder. |
| [`start`](#ManualRecordingController.start) | Start a recording of the shown channel into the live folder; returns its operation. |
| [`stop`](#ManualRecordingController.stop) | Stop taking frames; frames already taken are still written. |

<a id="ManualRecordingController.elapsed_s"></a>
### `ManualRecordingController.elapsed_s`

```python
elapsed_s: float  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/manual_recording/elapsed_s`.  
Raises nothing.

Seconds since the recording started; 0.0 when idle.

<a id="ManualRecordingController.is_draining"></a>
### `ManualRecordingController.is_draining`

```python
is_draining: bool  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/manual_recording/is_draining`.  
Raises nothing.

True while frames already taken are still being written, after the recording has stopped taking them.

<a id="ManualRecordingController.is_recording"></a>
### `ManualRecordingController.is_recording`

```python
is_recording: bool  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/manual_recording/is_recording`.  
Raises nothing.

True from `start` until the recording stops taking frames.

It stops at `stop`, or at an end `RecordingFinished.end_reason`
names, such as the duration limit (`video.max_duration_s`), the disk
running short, a lost or stalled camera, a failed write.

<a id="ManualRecordingController.pending_writes"></a>
### `ManualRecordingController.pending_writes`

```python
pending_writes: int  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/manual_recording/pending_writes`.  
Raises nothing.

Frames taken but not yet on disk.

<a id="ManualRecordingController.recording_dir"></a>
### `ManualRecordingController.recording_dir`

```python
recording_dir: Path | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/manual_recording/recording_dir`.  
Raises nothing.

The active (or last) recording's output folder.

<a id="ManualRecordingController.start"></a>
### `ManualRecordingController.start`

```python
def start(self) -> Operation[RecordingFinished]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `lane_override`.  
Route: `POST /api/v1/manual_recording/start`.

Start a recording of the shown channel into the live folder; returns its operation.

Reads `video.max_fps`, `video.max_duration_s`,
`video_recording_format` and the live folder as it starts. The
channel is the shown channel (`session.show_channel`), read once
the recording holds the scope, when no light can change and the
shown channel cannot move; a start that would make the name false is
refused. The frames are rendered in false color when that channel's stored
`false_color` is on, gray when it is off.

**Returns**

The recording's `Operation`: done once its frames, MP4 close and any hyperstack build are over and a new recording may start, with its `RecordingFinished`: why it ended, and how long saving ran on after the recording ended. Its `stop()` stops this recording as `stop` does, and does nothing once it has stopped, so it never stops a recording started later.

**Raises**

- `RecordingRefusedError`: The start cannot proceed, and nothing is committed: `'recording_active'`, a previous recording is still recording, draining or finishing; `'exclusive_activity_running'`, another exclusive activity is running; `'post_processing_running'`, a build is on the post-processing lane; `'falsifying_change_in_flight'`, a turret, frame or light change is under way; `'other_led_lit'`, an LED other than the shown channel's is lit; `'camera_holds_another_channel'`, the camera holds another channel's settings than the shown one's; `'changes_not_in_force'`, a change the scope recorded did not come into force within a capture's limit, whether the feed is dead or the change never settles; `'capture_location_unusable'`, the save location cannot be used; `'names_exhausted'`, the recording's name and every numbered variant are taken there; `'disk_space_insufficient'`, free disk at the save location is below what a start needs.
- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown. Nothing is committed.
- `ControlSessionRefusedError`: `'control_session_held'`, someone else holds the control session. Nothing is committed.
- `ObjectiveUnknownError`: No one can say which objective is in the light path, so the recording's frames would carry no scale. On a turret scope `'slot_unknown'`, `'slot_unassigned'` or `'not_in_catalog'`: the slot in the light path is not known, has no objective, or has one the catalog lacks. Without a turret `'none_selected'`: no objective has been confirmed. Nothing is committed.
- `CameraReadFailedError`: The camera did not answer the read of its frame size, or the latch of its clock the recording maps every frame through. Nothing is committed.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`RecordingRefusedError`](#RecordingRefusedError): `recording_active`, `exclusive_activity_running`, `post_processing_running`, `falsifying_change_in_flight`, `other_led_lit`, `camera_holds_another_channel`, `changes_not_in_force`, `capture_location_unusable`, `names_exhausted`, `disk_space_insufficient`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="ManualRecordingController.stop"></a>
### `ManualRecordingController.stop`

```python
def stop(self) -> None
```

Route: `POST /api/v1/manual_recording/stop`.  
Raises nothing.

Stop taking frames; frames already taken are still written.

The operation `start` returned is done once the file is finished.
Its `RecordingFinished.end_reason` is `STOPPED`; a recording
that ends on its own names its own end.

<a id="PostProcessingAPI"></a>
## `lumascope.PostProcessingAPI`

Reached through `session.post_processing`; on the wire, `/api/v1/post_processing/`.  
Held in: [`ScopeSession.post_processing`](#ScopeSession.post_processing).

The post-processing builds, each run on the post-processing lane.

| Member | Summary |
|---|---|
| [`build`](#PostProcessingAPI.build) | Run the chosen builds over `folder` in one call, in the order that keeps the data honest: z-project, stitch, composite, video. |
| [`start_build`](#PostProcessingAPI.start_build) | Start `build` without waiting for it; returns its `Operation`. |
| [`cell_count_size_scale`](#PostProcessingAPI.cell_count_size_scale) | The scale `method` counts an image of `shape` at, and what its size sliders stand for. |
| [`count_cells`](#PostProcessingAPI.count_cells) | Count the cells in the images directly in `folder` by `method`, writing `results.csv` into the folder and `method` beside it as `results_method.json`. |
| [`start_count_cells`](#PostProcessingAPI.start_count_cells) | Start `count_cells` without waiting for it; returns its `Operation`. |
| [`default_cell_count_method`](#PostProcessingAPI.default_cell_count_method) | The default cell-count method, for `count_cells(method=)`: `CellCountMethod()`. |
| [`enhance`](#PostProcessingAPI.enhance) | Quick Enhance `target` -- one image, or every image in a folder -- each to its own derived file beside its source. |
| [`start_enhance`](#PostProcessingAPI.start_enhance) | Start `enhance` without waiting for it; returns its `Operation`. |
| [`graph`](#PostProcessingAPI.graph) | Save the graph of column `y` against column `x` of the cell-count `results` file to `path` as a PNG. |
| [`graph_options`](#PostProcessingAPI.graph_options) | The columns of the cell-count `results` file a graph can take, and the trendlines the axes given so far take. |
| [`load_cell_count_method`](#PostProcessingAPI.load_cell_count_method) | The cell-count method saved in the file at `path`. |
| [`preview_cell_count`](#PostProcessingAPI.preview_cell_count) | Count the cells in `image` by `method`, as `count_cells` counts each image of a folder, and answer the outlines and the counts. |
| [`save_cell_count_method`](#PostProcessingAPI.save_cell_count_method) | Write `method` to `path` as a cell-count method file, which `load_cell_count_method` reads back. |

<a id="PostProcessingAPI.build"></a>
### `PostProcessingAPI.build`

```python
def build(
    self,
    folder: FilePath,
    *,
    zproject: ZProject | None = None,
    stitch: Stitch | None = None,
    composite: bool = False,
    video: Video | None = None,
    on_progress: ProgressCallback | None = None,
) -> BuildsResult
```

Marks: in-process; enters: `post_processing`.

Run the chosen builds over `folder` in one call, in the order that
keeps the data honest: z-project, stitch, composite, video.

A projection is made of raw slices, never of mosaics; a stitched
composite is made from the stitched channels, never by stitching
composites. Each build takes only what the build before it in this
call carried forward -- what that build made, and the images it did
not consume (an ordinary Add step's image beside a tiled stack) --
so the call makes the chain's product and its inputs, not every
combination the folder's images allow: z-project, stitch and
composite of a 2x2 tiled, 3-slice, 2-channel scan make 8
projections, 2 stitched projections and 1 composite. Every chosen
build's settings are checked before any build starts, and the call
runs as one task on the post-processing lane, so no other build
touches the folder between its steps.

A build with nothing to do in the folder -- video on a single-scan
run -- is skipped and named in the answer, and the next build takes
what it was given. Any other refusal or failure stops the call and is
raised as that build's own outcome, unchanged; the files the earlier
builds made are in the folder and its record, and the same call made
again rebuilds nothing already made and resumes at the build that
stopped, once its cause is gone. One that does not go -- a raw slice
missing -- stops the call there every time; the later builds can then
be made only from the raw captures, by a call that leaves that build
out.

**Args**

- `folder`: The folder of a protocol's captures; the builds read it and write their files into it.
- `zproject`: The z-projection's settings, or None for no z-projection.
- `stitch`: The stitch's settings, or None for no stitch.
- `composite`: True to merge each multi-channel position into one composite, its thresholds the user's configuration and its format its channels'; False for no composite.
- `video`: The video's settings, or None for no video.
- `on_progress`: Called with the percentage of the whole call and a line naming the build running (that build's own detail on the line below it), from the thread the builds run on; None for no progress.

**Raises**

- `LiveFolderPathRefusedError`: `'path_not_found'`, nothing is at `folder`; `'not_a_folder'`, a file is.
- `PostProcessingRefusedError`: `'invalid_setting'`, no build is chosen, or a chosen build's setting is one its own member refuses, before anything is queued; or the refusal of the build that stopped the call, its `operation` naming it: `'protocol_data_unreadable'`, `'no_images'`, `'unsupported_source_format'`, `'output_outside_folder'`, `'collision'`, `'excluded_inputs'`, `'names_exhausted'` or `'manifest_unreadable'` (a recording's details file that cannot be read). A build with nothing to do is skipped, never raised.
- `PostProcessingFailedError`: the build that stopped the call did not produce everything; its `operation` names it: `'post_processing_failed'`, it produced nothing; `'post_processing_incomplete'`, it produced part, named in `produced_paths`.
- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started.

**Outcomes**

- [`PostProcessingRefusedError`](#PostProcessingRefusedError): `names_exhausted`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `disk_space_insufficient`, `capture_location_unusable`, `invalid_setting`, `protocol_data_unreadable`, `no_images`, `unsupported_source_format`, `output_outside_folder`, `collision`, `excluded_inputs`, `manifest_unreadable`
- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `path_not_found`, `not_a_folder`
- [`PostProcessingFailedError`](#PostProcessingFailedError): `post_processing_failed`, `post_processing_incomplete`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="PostProcessingAPI.start_build"></a>
### `PostProcessingAPI.start_build`

```python
def start_build(
    self,
    folder: FilePath,
    *,
    zproject: ZProject | None = None,
    stitch: Stitch | None = None,
    composite: bool = False,
    video: Video | None = None,
    on_progress: ProgressCallback | None = None,
) -> Operation[BuildsResult]
```

Marks: enters: `post_processing`.  
Route: `POST /api/v1/post_processing/start_build`.

Start `build` without waiting for it; returns its `Operation`.

The same builds, in the same order, as one task on the
post-processing lane; the operation is done with what `build` would
have returned or raised. A build has no stop: once started it runs to
its end.

**Args**

- `folder`: As for `build`.
- `zproject`: As for `build`.
- `stitch`: As for `build`.
- `composite`: As for `build`.
- `video`: As for `build`.
- `on_progress`: As for `build`.

**Raises**

- `PostProcessingRefusedError`: `'invalid_setting'`, no build is chosen, or a chosen build's setting is one its own member refuses; nothing was queued. Every other refusal and failure `build` raises, the operation raises.
- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`PostProcessingRefusedError`](#PostProcessingRefusedError): `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `disk_space_insufficient`, `capture_location_unusable`
- 422: [`PostProcessingRefusedError`](#PostProcessingRefusedError): `invalid_setting`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="PostProcessingAPI.cell_count_size_scale"></a>
### `PostProcessingAPI.cell_count_size_scale`

```python
def cell_count_size_scale(
    self,
    method: CellCountMethod,
    *,
    shape: tuple[int, ...] | None = None,
    pixel_size_um: float | None = None,
) -> CellCountSizeScale
```

Route: `POST /api/v1/post_processing/cell_count_size_scale`.

The scale `method` counts an image of `shape` at, and what its size sliders stand for.

The scale is the one `preview_cell_count` and `count_cells`
measure at: the method's `pixels_per_um`, else `pixel_size_um`, else
pixels. Each slider's top stop is the largest size the image holds
at that scale, and its low end is stretched, so the small sizes most
methods bound get most of the travel.

**Args**

- `method`: The cell-count method the image is counted by.
- `shape`: The image's rows and columns (and channels), or None for no image yet, when a slider position stands for its own size.
- `pixel_size_um`: The image's own scale in um per pixel, or None when it states none.

**Raises**

- `PostProcessingRefusedError`: `'invalid_setting'`, `shape` is not an image's rows and columns, each at least one, or `pixel_size_um` is not a positive number of um per pixel.

**Outcomes by REST status**

- 422: [`PostProcessingRefusedError`](#PostProcessingRefusedError): `invalid_setting`

<a id="PostProcessingAPI.count_cells"></a>
### `PostProcessingAPI.count_cells`

```python
def count_cells(
    self,
    folder: FilePath,
    *,
    method: CellCountMethod,
    channel: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> CellCountResult
```

Marks: in-process; enters: `post_processing`.

Count the cells in the images directly in `folder` by `method`,
writing `results.csv` into the folder and `method` beside it as
`results_method.json`.

In a run's folder (or a folder inside one) only the images the run's
record names are counted: its captures and what builds made from
them. In a folder with no run record every image is, but a Quick
Enhance copy. Rows are in the order the images were taken, then by
name.

**Args**

- `folder`: The folder of images to count. An earlier count's results and method there are kept: this count's pair takes the next free number, `results_001.csv` with `results_001_method.json`, and the answer names it.
- `method`: The cell-count method to count by.
- `channel`: The one channel to count, by its key; None counts every channel. An image is of the channel its file states, else its run record's, an old run's name (`Blue`) read as the channel it names today; one of another channel, or of none, is left out.
- `on_progress`: Called with a percentage and what the count is doing, from the thread it runs on; None for no progress.

**Returns**

The results table, the method file, how many images were counted, each image left out and why, and the outcome in words.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not one of this release's channels, before the count is queued.
- `LiveFolderPathRefusedError`: `'path_not_found'`, nothing is at `folder`; `'not_a_folder'`, a file is.
- `PostProcessingRefusedError`: `'method_invalid'`, a `method` sent as its fields holds what `CellCountMethod` refuses; `'protocol_data_unreadable'`, the run's record, its protocol or its post-processing record cannot be read, or the protocol is gone; `'names_exhausted'`, every numbered name for the results is taken; `'no_images'`, the folder holds no image file; or its images hold nothing to count (`'no_data'`).
- `PostProcessingFailedError`: `'post_processing_failed'`, the results could not be written, or the method before them; `'post_processing_incomplete'`, the results were written and the method after them was not, or some images could not be counted: the results hold every image that was, and the error names the rest.
- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started.

**Outcomes**

- [`PostProcessingRefusedError`](#PostProcessingRefusedError): `names_exhausted`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `disk_space_insufficient`, `capture_location_unusable`, `method_invalid`, `protocol_data_unreadable`, `no_images`, `no_data`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`
- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `path_not_found`, `not_a_folder`
- [`PostProcessingFailedError`](#PostProcessingFailedError): `post_processing_failed`, `post_processing_incomplete`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="PostProcessingAPI.start_count_cells"></a>
### `PostProcessingAPI.start_count_cells`

```python
def start_count_cells(
    self,
    folder: FilePath,
    *,
    method: CellCountMethod,
    channel: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> Operation[CellCountResult]
```

Marks: enters: `post_processing`.  
Route: `POST /api/v1/post_processing/start_count_cells`.

Start `count_cells` without waiting for it; returns its `Operation`.

The same count, as one task on the post-processing lane; the
operation is done with what `count_cells` would have returned or
raised. A count has no stop: once started it runs to its end.

**Args**

- `folder`: As for `count_cells`.
- `method`: As for `count_cells`.
- `channel`: As for `count_cells`.
- `on_progress`: As for `count_cells`.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not one of this release's channels; nothing was queued. Every other refusal and failure `count_cells` raises, the operation raises.
- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`PostProcessingRefusedError`](#PostProcessingRefusedError): `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `disk_space_insufficient`, `capture_location_unusable`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="PostProcessingAPI.default_cell_count_method"></a>
### `PostProcessingAPI.default_cell_count_method`

```python
default_cell_count_method: CellCountMethod  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/post_processing/default_cell_count_method`.  
Raises nothing.

The default cell-count method, for `count_cells(method=)`:
`CellCountMethod()`.

<a id="PostProcessingAPI.enhance"></a>
### `PostProcessingAPI.enhance`

```python
def enhance(
    self,
    target: FilePath,
    *,
    on_progress: ProgressCallback | None = None,
    on_derived_image: Callable[[np.ndarray, int], None] | None = None,
) -> EnhanceResult
```

Marks: in-process; enters: `post_processing`.

Quick Enhance `target` -- one image, or every image in a folder --
each to its own derived file beside its source.

Each step -- auto-levels, gamma, illumination correction, denoise,
sharpening -- runs as its switch in the `quick_enhance` settings
says, read when the enhance is asked, so a folder is enhanced one way
throughout. A switch is changed through `update_settings`:
`update_settings('quick_enhance.sharpen_enabled', False)`.

**Args**

- `target`: The image file, or the folder of images, to enhance.
- `on_progress`: Called with a percentage and what the enhance is doing, from the thread it runs on; None for no progress.
- `on_derived_image`: Called with each enhanced image and its significant bits as it is saved, for a caller that shows it.

**Returns**

Each derived file, the folder they are in, and the outcome in words.

**Raises**

- `LiveFolderPathRefusedError`: `'path_not_found'`, nothing is at `target`.
- `PostProcessingRefusedError`: `'unreadable'`, `target` is a file that is not an image Quick Enhance can read; `'no_images'`, a folder that holds no image file; `'no_data'`, a folder whose images are none it can read.
- `PostProcessingFailedError`: a file could not be enhanced; a folder's images after it are still tried. The disk had no room for an image, its size and 500 MB more, as a run's write is judged: the enhance stopped there, and no image after it was tried. `'post_processing_failed'`, no image was written; `'post_processing_incomplete'`, some of a folder's were, named in `produced_paths`.
- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started.

**Outcomes**

- [`PostProcessingRefusedError`](#PostProcessingRefusedError): `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `disk_space_insufficient`, `capture_location_unusable`, `unreadable`, `no_images`, `no_data`
- [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `path_not_found`
- [`PostProcessingFailedError`](#PostProcessingFailedError): `post_processing_failed`, `post_processing_incomplete`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="PostProcessingAPI.start_enhance"></a>
### `PostProcessingAPI.start_enhance`

```python
def start_enhance(
    self,
    target: FilePath,
    *,
    on_progress: ProgressCallback | None = None,
    on_derived_image: Callable[[np.ndarray, int], None] | None = None,
) -> Operation[EnhanceResult]
```

Marks: enters: `post_processing`.  
Route: `POST /api/v1/post_processing/start_enhance`.

Start `enhance` without waiting for it; returns its `Operation`.

The same enhance, its settings read when it is asked, as one task on
the post-processing lane; the operation is done with what `enhance`
would have returned or raised. An enhance has no stop: once started
it runs to its end.

**Args**

- `target`: As for `enhance`.
- `on_progress`: As for `enhance`.
- `on_derived_image`: As for `enhance`.

**Raises**

- `SessionClosingError`: `'session_closing'`, the session's close is running or has finished; nothing was started. Every refusal and failure `enhance` raises, the operation raises.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`PostProcessingRefusedError`](#PostProcessingRefusedError): `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `disk_space_insufficient`, `capture_location_unusable`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="PostProcessingAPI.graph"></a>
### `PostProcessingAPI.graph`

```python
def graph(
    self,
    results: FilePath | None,
    path: FilePath,
    *,
    x: str | None,
    y: str | None,
    trendline: Trendline | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    title: str = '',
) -> GraphResult
```

Marks: enters: `post_processing`.  
Route: `POST /api/v1/post_processing/graph`.

Save the graph of column `y` against column `x` of the cell-count
`results` file to `path` as a PNG.

**Args**

- `results`: The cell-count results file, as `count_cells` writes it; None is refused.
- `path`: The PNG to write, its name ending in `.png`; a missing folder is made where it sends it.
- `x`: The column on the X axis; None is refused.
- `y`: The column on the Y axis; None is refused.
- `trendline`: One of the kinds `graph_options` names for `x` and `y`, or None for none.
- `x_label`: The X axis's label; None labels it with `x`.
- `y_label`: The Y axis's label; None labels it with `y`.
- `title`: The graph's title; empty for none.

**Returns**

The PNG written and the outcome in words.

**Raises**

- `LiveFolderPathRefusedError`: `'path_not_found'`, nothing is at `results`; `'not_a_file'`, a folder is there or at `path`; `'wrong_extension'`, `path` does not end in `.png` (in any case), which is not added; `'not_a_folder'`, a file is where its folder would be. Nothing is written.
- `PostProcessingRefusedError`: `'graph_incomplete'`, no `results` file or no `x` or `y` is given; `'results_unreadable'`, the file cannot be graphed; `'axis_not_plottable'`, `x` or `y` is not a column that axis can take; `'fit_impossible'`, the values cannot give the `trendline`. Nothing is written.
- `ArgumentRefusedError`: `'not_offered'`, the `trendline` is not one `x` and `y` take, offering those they take. Nothing is written.
- `PostProcessingFailedError`: `'post_processing_failed'`, the folder or the file could not be written; the message names the file and the system's reason, and a graph saved there before is left as it was.

**Outcomes by REST status**

- 409: [`PostProcessingRefusedError`](#PostProcessingRefusedError): `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `disk_space_insufficient`, `capture_location_unusable`
- 422: [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `path_not_found`, `not_a_file`, `wrong_extension`, `not_a_folder`; [`PostProcessingRefusedError`](#PostProcessingRefusedError): `graph_incomplete`, `results_unreadable`, `axis_not_plottable`, `fit_impossible`; [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`
- 500: [`PostProcessingFailedError`](#PostProcessingFailedError): `post_processing_failed`

<a id="PostProcessingAPI.graph_options"></a>
### `PostProcessingAPI.graph_options`

```python
def graph_options(
    self,
    results: FilePath,
    *,
    x: str | None = None,
    y: str | None = None,
) -> GraphOptions
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/post_processing/graph_options`.

The columns of the cell-count `results` file a graph can take, and
the trendlines the axes given so far take.

Read on the caller's thread, not the post-processing lane, so a form
filling its choices does not wait behind a build.

**Args**

- `results`: The cell-count results file, as `count_cells` writes it.
- `x`: The X axis's column chosen so far, or None for none yet.
- `y`: The Y axis's column chosen so far, or None for none yet.

**Raises**

- `LiveFolderPathRefusedError`: `'path_not_found'`, nothing is at `results`; `'not_a_file'`, a folder is.
- `PostProcessingRefusedError`: `'results_unreadable'`, the file cannot be graphed; `'axis_not_plottable'`, `x` or `y` is not a column that axis can take.

**Outcomes by REST status**

- 422: [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `path_not_found`, `not_a_file`; [`PostProcessingRefusedError`](#PostProcessingRefusedError): `results_unreadable`, `axis_not_plottable`

<a id="PostProcessingAPI.load_cell_count_method"></a>
### `PostProcessingAPI.load_cell_count_method`

```python
def load_cell_count_method(self, path: FilePath) -> CellCountMethod
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/post_processing/load_cell_count_method`.

The cell-count method saved in the file at `path`.

Read on the caller's thread, not the post-processing lane, so a
form taking a method does not wait behind a build. A file saved
before the count read each image's scale carries the old fixed
default of 1.0 pixels per um, which the load drops, saying so
once.

**Args**

- `path`: The method file to read, as `save_cell_count_method` writes it.

**Raises**

- `PostProcessingRefusedError`: `'method_unreadable'`, the file cannot be read or is not a method file; `'method_invalid'`, it holds a method the count cannot use. The message names the file.

**Outcomes by REST status**

- 422: [`PostProcessingRefusedError`](#PostProcessingRefusedError): `method_unreadable`, `method_invalid`

<a id="PostProcessingAPI.preview_cell_count"></a>
### `PostProcessingAPI.preview_cell_count`

```python
def preview_cell_count(
    self,
    image: CellCountImage,
    method: CellCountMethod,
    *,
    pixel_size_um: float | None,
) -> CellCountPreview
```

Marks: in-process.

Count the cells in `image` by `method`, as `count_cells` counts
each image of a folder, and answer the outlines and the counts.

Counted on the caller's thread, not the post-processing lane, so a
form previewing a method while a build or a run goes on is not held
behind it. The image is measured at the scale `count_cells` would
measure its file at: the method's `pixels_per_um`, else
`pixel_size_um`, else in pixels. An image of a channel is counted as
that channel's mono, as `count_cells` counts its file.

The outlined image is red-green-blue: a mono image in its channel's
color (`ScopeSession.channel_colors`), gray with no channel, and a
color image in its own colors; the outlines are in the complement of
the image's color, brightened to full, and orange on gray.

**Args**

- `image`: The pixels the caller holds, with their depth and channel, so a form that adjusts the method reads no file.
- `method`: The cell-count method to count by.
- `pixel_size_um`: The scale the image states, in um per pixel, or None when it states none.

**Raises**

- `PostProcessingRefusedError`: `'no_scale'`, the image is counted in pixels and `method` bounds an area or a perimeter, which are in um; `'invalid_setting'`, `pixel_size_um` is not a positive number of um per pixel.
- `ArgumentRefusedError`: `'out_of_range'`, the image's `significant_bits` is outside 1 to 16, the depths a frame's 16-bit container holds; `'channel_unknown'`, its `channel` is not one of this release's channels.

**Outcomes**

- [`PostProcessingRefusedError`](#PostProcessingRefusedError): `no_scale`, `invalid_setting`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`, `channel_unknown`

<a id="PostProcessingAPI.save_cell_count_method"></a>
### `PostProcessingAPI.save_cell_count_method`

```python
def save_cell_count_method(self, method: CellCountMethod, path: FilePath) -> None
```

Route: `POST /api/v1/post_processing/save_cell_count_method`.

Write `method` to `path` as a cell-count method file, which
`load_cell_count_method` reads back.

Written on the caller's thread, as the load is read, and written
whole: a write that fails leaves a method saved there before as it
was.

**Args**

- `method`: The cell-count method to write.
- `path`: The file to write, its name ending in `.json`; a missing folder is made where it sends it.

**Raises**

- `LiveFolderPathRefusedError`: `'not_a_file'`, a folder is at `path`; `'wrong_extension'`, its name does not end in `.json` (in any case), which is not added; `'not_a_folder'`, a file is where its folder would be. Nothing is written.
- `PostProcessingRefusedError`: `'method_invalid'`, a `method` sent as its fields holds what `CellCountMethod` refuses. Nothing is written.
- `PostProcessingFailedError`: `'post_processing_failed'`, the disk refused the folder or the write; chained from its `OSError`, and the words give the system's reason. A method saved there before is kept.

**Outcomes by REST status**

- 422: [`LiveFolderPathRefusedError`](#LiveFolderPathRefusedError): `not_a_file`, `wrong_extension`, `not_a_folder`; [`PostProcessingRefusedError`](#PostProcessingRefusedError): `method_invalid`
- 500: [`PostProcessingFailedError`](#PostProcessingFailedError): `post_processing_failed`

<a id="Lumascope"></a>
## `lumascope.Lumascope`

Reached through `session.scope`; on the wire, `/api/v1/scope/`.  
Held in: [`ScopeSession.scope`](#ScopeSession.scope).

The microscope: its boards and camera, reached through its sub-APIs.

| Member | Summary |
|---|---|
| [`all_labware`](#Lumascope.all_labware) | Every plate of the installation, read once at bring-up, in the catalog's order. |
| [`all_objectives`](#Lumascope.all_objectives) | Every objective of the installation, read once at bring-up, in the order they are offered. |
| [`all_scope_models`](#Lumascope.all_scope_models) | Every scope model of the installation, read once at bring-up, in the catalog's order. |
| [`labware`](#Lumascope.labware) | The installation's plate `labware_id` names, by its catalog key or a retired one. |
| [`motion_expected`](#Lumascope.motion_expected) | Whether this scope's model has a motor board at all. |
| [`objective`](#Lumascope.objective) | The installation's objective `objective_id` names, by its catalog key. |
| [`simulation`](#Lumascope.simulation) | The faults a simulated scope presents, switched on by name. |
| [`unconnected_parts`](#Lumascope.unconnected_parts) | The parts this scope needs that are not connected. |

**Fields**

- <a id="Lumascope.camera"></a>`camera`: `CameraAPI` -- The camera's settings, reads and holds (`CameraAPI`).
- <a id="Lumascope.capabilities"></a>`capabilities`: `ScopeCapabilities` -- What this scope has (`ScopeCapabilities`), read once when the scope is built and fixed for its life.
- <a id="Lumascope.channel_identity"></a>`channel_identity`: `ChannelIdentity` -- Which model this scope is and the channels it has (`ChannelIdentity`).
- <a id="Lumascope.diagnostics"></a>`diagnostics`: `DiagnosticsAPI` -- The boards' and camera's diagnostic reads and probes (`DiagnosticsAPI`).
- <a id="Lumascope.illumination"></a>`illumination`: `IlluminationAPI` -- The LEDs: which channel is lit, and lighting and darkening them (`IlluminationAPI`).
- <a id="Lumascope.imaging"></a>`imaging`: `ImagingAPI` -- Live frames: frame listeners, streaming, the delivered rate and whether a frame counts after a change; a still is `ScopeSession.capture_still` (`ImagingAPI`).
- <a id="Lumascope.motion"></a>`motion`: `MotionAPI` -- The stage, focus and turret: moves, homes and positions (`MotionAPI`).
- <a id="Lumascope.runtime_state"></a>`runtime_state`: `RuntimeState` -- The user configuration the scope acts on -- labware, objective, turret and stage -- read from the session's settings (`RuntimeState`).

<a id="Lumascope.all_labware"></a>
### `Lumascope.all_labware`

```python
all_labware: tuple[Labware, ...]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/all_labware`.  
Raises nothing.

Every plate of the installation, read once at bring-up, in the catalog's order.

Each record is read-only and carries its `id`, the key
`labware` takes. Slides and Petri dishes are not offered yet.

<a id="Lumascope.all_objectives"></a>
### `Lumascope.all_objectives`

```python
all_objectives: tuple[Objective, ...]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/all_objectives`.  
Raises nothing.

Every objective of the installation, read once at bring-up, in the order they are offered.

Each maker's objectives are listed together, the makers in the order
each first appears in the catalog; within a maker they rise by
magnification. Each record is read-only and carries its `id`, the
key `objective` takes.

<a id="Lumascope.all_scope_models"></a>
### `Lumascope.all_scope_models`

```python
all_scope_models: tuple[ScopeModel, ...]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/all_scope_models`.  
Raises nothing.

Every scope model of the installation, read once at bring-up, in the catalog's order.

Each record is read-only and carries its `id`, its name in the
catalog, the name `ScopeSession.select_model` takes.

<a id="Lumascope.labware"></a>
### `Lumascope.labware`

```python
def labware(self, labware_id: str) -> Labware
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/labware`.

The installation's plate `labware_id` names, by its catalog key or a retired one.

A protocol or settings file written before a plate was renamed
carries the old name; the plate it now lives under is answered.

**Args**

- `labware_id`: The plate's key in the labware catalog, or a name it has retired.

**Raises**

- `CatalogNameRefusedError`: `'labware_unknown'`, the catalog holds no plate under `labware_id` or a retired name of it; `offered` carries the plates it holds.

**Outcomes by REST status**

- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `labware_unknown`

<a id="Lumascope.motion_expected"></a>
### `Lumascope.motion_expected`

```python
motion_expected: bool  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion_expected`.  
Raises nothing.

Whether this scope's model has a motor board at all.

False for a manual scope (an LS620, LS560 or LS460): it is complete
without one, so its absence is not a disconnection. Set from the
model's catalog entry when the scope is brought up; True before that.

<a id="Lumascope.objective"></a>
### `Lumascope.objective`

```python
def objective(self, objective_id: str) -> Objective
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/objective`.

The installation's objective `objective_id` names, by its catalog key.

The key alone names an objective: a short name or a magnification
that fits two objectives is refused, never matched to one.

**Args**

- `objective_id`: The objective's catalog key.

**Raises**

- `CatalogNameRefusedError`: `'objective_not_in_catalog'`, the catalog holds no objective keyed `objective_id`; `offered` carries the keys it holds.

**Outcomes by REST status**

- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `objective_not_in_catalog`

<a id="Lumascope.simulation"></a>
### `Lumascope.simulation`

```python
simulation: SimulationAPI  # property
```

Marks: reads (changes nothing).  
Raises nothing.

The faults a simulated scope presents, switched on by name.

On the wire as in-process, but for two members that take or hand
out an in-process object. Every member refuses on a real scope.

<a id="Lumascope.unconnected_parts"></a>
### `Lumascope.unconnected_parts`

```python
unconnected_parts: tuple[Board, ...]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/unconnected_parts`.  
Raises nothing.

The parts this scope needs that are not connected.

Each term is the one the matching single-board question asks, so
a run gate and a per-board gate cannot disagree about the same
hardware. Each term reads its driver's own flags, with no exchange
with the board or the camera.

A scope whose model has no motor board is not asked for one: a
manual scope is complete without it.

**Returns**

Each of `LED`, `MOTOR` and `CAMERA` that is not connected, in that order; empty when all are. A sentence names them the LED controller, the motor controller and the camera.

<a id="CameraAPI"></a>
## `lumascope.CameraAPI`

Reached through `session.scope.camera`; on the wire, `/api/v1/scope/camera/`.  
Held in: [`Lumascope.camera`](#Lumascope.camera).

The camera's settings: each one's setter, its property and its read.

A property (`gain_db`, `exposure_ms`, ...) answers what the camera
last reported or took, with no camera read, and None when that is
unknown. A `read_*` asks the camera now, on the camera's lane,
admitted whatever holds the scope. A setter is one command on that lane,
waited for; a write the camera does not take raises
`CameraSettingRejected`. The gain, exposure and auto-mode setters
write the camera alone: a capture of a channel uses that channel's
stored settings (`ScopeSession.set_channel_settings`).

| Member | Summary |
|---|---|
| [`applied_auto_gain_for`](#CameraAPI.applied_auto_gain_for) | What a stored auto-gain preference becomes on the attached camera. |
| [`applied_exposure_ms_for`](#CameraAPI.applied_exposure_ms_for) | What a stored exposure becomes on the attached camera. |
| [`applied_gain_db_for`](#CameraAPI.applied_gain_db_for) | What a stored gain becomes on the attached camera. |
| [`apply`](#CameraAPI.apply) | Apply a gain, an exposure and an auto-gain mode in one batched call, and wait. |
| [`auto_exposure`](#CameraAPI.auto_exposure) | The camera's auto-exposure mode, as the camera last reported or took it; None when unknown. Its writers: `set_auto_exposure`; auto-gain, whose arm, lock and one-shot switch exposure with the gain; and a fresh read of the camera's mode. |
| [`auto_gain`](#CameraAPI.auto_gain) | The camera's auto-gain mode, as the camera last reported or took it; None when unknown. Its writers: an arm, the lock that ends it, a one-shot (`ONCE` until a read finds it ended), and a fresh read of the camera's mode. |
| [`binning`](#CameraAPI.binning) | The binning factor the camera last reported or took; None when unknown. |
| [`black_level`](#CameraAPI.black_level) | The black level the camera last reported or took (see `read_black_level`); None when unknown or the camera reports none. |
| [`exposure_ms`](#CameraAPI.exposure_ms) | The exposure in ms the camera last reported or took; None when unknown. |
| [`frame_at_binning`](#CameraAPI.frame_at_binning) | The frame `set_binning(size)` will ask the camera for; nothing is applied. |
| [`frame_size`](#CameraAPI.frame_size) | The size of the frames the camera delivers, as it last reported or took it, in pixels after binning; None when unknown. |
| [`gain_db`](#CameraAPI.gain_db) | The gain in dB the camera last reported or took; None when unknown. |
| [`high_conversion_gain`](#CameraAPI.high_conversion_gain) | Whether the camera's high conversion gain is on, as the camera last took it; None when unknown, as after a value the camera refused. No driver reads it back. A camera without the mode is at its standard conversion gain: False. |
| [`image_mode`](#CameraAPI.image_mode) | The image mode captures are taken in: the saved one, which `set_image_mode` writes. The camera holds no copy of a mode, only the pixel format the mode chose (`pixel_format`). |
| [`line_noise_reduction`](#CameraAPI.line_noise_reduction) | Whether the camera's line-noise filter is on, as the camera last took it; None when unknown. No driver reads it back. A camera without the filter reads unfiltered: False. |
| [`lock_auto_gain`](#CameraAPI.lock_auto_gain) | Lock a standing continuous auto-gain arm and return the result. |
| [`pixel_alignment`](#CameraAPI.pixel_alignment) | Return the camera's deliverable frame-size granularity. |
| [`pixel_format`](#CameraAPI.pixel_format) | The pixel format the camera last reported or took (e.g. `'Mono12'`), chosen by `set_image_mode`; None when unknown. |
| [`read_binning`](#CameraAPI.read_binning) | Read the camera's binning factor from the camera. |
| [`read_black_level`](#CameraAPI.read_black_level) | Read the camera's black level from the camera. |
| [`read_black_level_range`](#CameraAPI.read_black_level_range) | Read the range `set_black_level` accepts, live, in the units of `read_black_level`. |
| [`read_exposure_ms`](#CameraAPI.read_exposure_ms) | Read the camera's exposure time from the camera, in milliseconds. |
| [`read_frame_rate_fps`](#CameraAPI.read_frame_rate_fps) | Read from the camera the frame rate its current settings allow, in frames per second. |
| [`read_frame_size`](#CameraAPI.read_frame_size) | Read the size of the frames the camera delivers, from the camera. |
| [`read_gain_db`](#CameraAPI.read_gain_db) | Read the camera's gain from the camera, in dB. |
| [`read_pixel_format`](#CameraAPI.read_pixel_format) | Read the camera's pixel format from the camera (e.g. `'Mono12'`). |
| [`set_auto_exposure`](#CameraAPI.set_auto_exposure) | Put the camera's auto-exposure in `mode`, and wait for it. |
| [`set_auto_gain`](#CameraAPI.set_auto_gain) | Put the camera's auto-gain in `mode`, and wait for it. |
| [`set_binning`](#CameraAPI.set_binning) | Bin the camera by `size`, keep the framed region, and save both. |
| [`set_black_level`](#CameraAPI.set_black_level) | Set the camera's black level, wait for it, and answer with the value in effect. |
| [`set_exposure_ms`](#CameraAPI.set_exposure_ms) | Set the camera exposure time, wait for it, and answer with the exposure in effect. |
| [`set_frame_size`](#CameraAPI.set_frame_size) | Frame the camera at `width` x `height` at the binning it holds, and save it. |
| [`set_gain_db`](#CameraAPI.set_gain_db) | Set the camera gain, wait for it, and answer with the gain in effect. |
| [`set_high_conversion_gain`](#CameraAPI.set_high_conversion_gain) | Turn the camera's high conversion gain on or off, then save it. |
| [`set_image_mode`](#CameraAPI.set_image_mode) | Capture in `mode`: apply the camera format it needs, then save it. |
| [`set_line_noise_reduction`](#CameraAPI.set_line_noise_reduction) | Turn the camera's line-noise filter on or off, then save it. |
| [`setting_limits`](#CameraAPI.setting_limits) | The gain and exposure the camera takes now; no camera read. |

<a id="CameraAPI.applied_auto_gain_for"></a>
### `CameraAPI.applied_auto_gain_for`

```python
def applied_auto_gain_for(self, stored_auto_gain: bool) -> AppliedAutoGain
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/applied_auto_gain_for`.  
Raises nothing.

What a stored auto-gain preference becomes on the attached camera.

See `applied_gain_db_for`; the same contract for the mode. A camera
without hardware auto-gain runs manual whatever the channel stored, and
the stored preference is left alone so a camera that has the mode
takes it again.

**Args**

- `stored_auto_gain`: Whether a channel stores auto-gain on.

<a id="CameraAPI.applied_exposure_ms_for"></a>
### `CameraAPI.applied_exposure_ms_for`

```python
def applied_exposure_ms_for(self, stored_exposure_ms: float) -> AppliedExposure
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/applied_exposure_ms_for`.

What a stored exposure becomes on the attached camera.

See `applied_gain_db_for`; the same contract for the other
quantity, so both travel the same path to hardware and to display.

**Args**

- `stored_exposure_ms`: The exposure a channel stores, in milliseconds.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, the exposure is not a finite number.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera's range could not be read after its last readout change (`setting_limits`).

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`

<a id="CameraAPI.applied_gain_db_for"></a>
### `CameraAPI.applied_gain_db_for`

```python
def applied_gain_db_for(self, stored_gain_db: float) -> AppliedGain
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/applied_gain_db_for`.

What a stored gain becomes on the attached camera.

The stored gain clamped to the attached camera's range, the gain a
channel's settings put on it. The stored value is left as it is,
so a camera with a wider range takes it again.

**Args**

- `stored_gain_db`: The gain a channel stores, in dB.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, the gain is not a finite number.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera's range could not be read after its last readout change (`setting_limits`).

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`

<a id="CameraAPI.apply"></a>
### `CameraAPI.apply`

```python
def apply(
    self,
    gain_db: float,
    exposure_ms: float,
    auto_gain: CameraAutoMode | None = None,
    auto_gain_settings: AutoGainSettings | None = None,
    resume_after_capture: bool = True,
    channel: str | None = None,
) -> CameraSettingsInEffect
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/camera/apply`.

Apply a gain, an exposure and an auto-gain mode in one batched call, and wait.

The batch is one command on the camera's lane, so no other camera
command lands between its writes. Turning auto-gain off goes first
and arming it last, so the gain and the exposure are written with
the camera's loop off; an arm may lower the exposure to its own
ceiling, `auto_gain_settings`' `max_exposure_ms`. Every write is
attempted even when an earlier one is refused, so one refused setting
does not leave the others at a previous channel's values; the refusal
is raised once all have run. A gain or an exposure past the camera's
range is set at its end and told, in one notice for both, as
`set_gain_db` and `set_exposure_ms` tell theirs.

**Args**

- `gain_db`: The gain in dB, at least 0.
- `exposure_ms`: The exposure time in milliseconds, above 0.
- `auto_gain`: The auto-gain mode the camera is left in: `CameraAutoMode.CONTINUOUS` arms it from `auto_gain_settings`; `OFF` turns it off; None, the default, leaves the mode as it is and writes none.
- `auto_gain_settings`: The arm's settings; given with `CONTINUOUS`, and only with it.
- `resume_after_capture`: With `auto_gain` `CONTINUOUS`, whether a capture that locks the arm re-arms it afterwards (live view) or leaves the camera at the locked values (a protocol step).
- `channel`: The channel these settings belong to, named in the log line; None, the default, names none.

**Returns**

CameraSettingsInEffect: The gain and the exposure now in effect.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, an `auto_gain` other than `CONTINUOUS` or `OFF`; `'missing_key'`, `CONTINUOUS` without `auto_gain_settings`; `'not_read'`, `auto_gain_settings` with any other `auto_gain`; `'not_a_number'`, one of the settings, the gain or the exposure is not a finite number; `'out_of_range'`, the gain is below 0, the exposure 0 or below, or one of the settings outside its range; `'gain_range_inverted'`, the settings' minimum gain is above their maximum; `'not_offered'`, the settings' `profile` is not an `AutoGainProfile`. Nothing was written.
- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; nothing was written.
- `CameraSettingRejected`: The camera did not take the gain, the exposure or the auto-gain change. When more than one, `setting` names each, comma-separated, `requested` holds their values in that order, the message carries each sentence, and the reason is the first any of them carries of `'camera_no_answer'`, `'camera_read_failed'` and `'camera_rejected'`. With the camera's range unread (`setting_limits`), `'camera_read_failed'` naming the gain, the exposure and the auto-gain mode asked for, none of which was written.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`, `missing_key`, `not_read`, `out_of_range`, `gain_range_inverted`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_no_answer`, `camera_read_failed`, `camera_rejected`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.auto_exposure"></a>
### `CameraAPI.auto_exposure`

```python
auto_exposure: CameraAutoMode | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/auto_exposure`.  
Raises nothing.

The camera's auto-exposure mode, as the camera last reported or took
it; None when unknown. Its writers: `set_auto_exposure`; auto-gain,
whose arm, lock and one-shot switch exposure with the gain; and a
fresh read of the camera's mode.

<a id="CameraAPI.auto_gain"></a>
### `CameraAPI.auto_gain`

```python
auto_gain: CameraAutoMode | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/auto_gain`.  
Raises nothing.

The camera's auto-gain mode, as the camera last reported or took it;
None when unknown. Its writers: an arm, the lock that ends it, a
one-shot (`ONCE` until a read finds it ended), and a fresh read
of the camera's mode.

<a id="CameraAPI.binning"></a>
### `CameraAPI.binning`

```python
binning: int | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/binning`.  
Raises nothing.

The binning factor the camera last reported or took; None when unknown.

<a id="CameraAPI.black_level"></a>
### `CameraAPI.black_level`

```python
black_level: float | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/black_level`.  
Raises nothing.

The black level the camera last reported or took (see
`read_black_level`); None when unknown or the camera reports none.

<a id="CameraAPI.exposure_ms"></a>
### `CameraAPI.exposure_ms`

```python
exposure_ms: float | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/exposure_ms`.  
Raises nothing.

The exposure in ms the camera last reported or took; None when unknown.

Under a continuous auto-gain arm the camera chooses its own exposure,
and this is the one from before the arm until `read_exposure_ms`
reads the camera's.

<a id="CameraAPI.frame_at_binning"></a>
### `CameraAPI.frame_at_binning`

```python
def frame_at_binning(self, size: int) -> FrameSize
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/frame_at_binning`.

The frame `set_binning(size)` will ask the camera for; nothing is applied.

The same arithmetic the apply uses, answered from the saved region
and the camera's limits, so a display can show the new frame beside
the new binning while the apply is still running. The camera's own
answer (its grid, its minimum at the new binning) can differ; the
saved frame after the apply is the truth.

**Args**

- `size`: The binning factor, one the camera offers.

**Returns**

FrameSize: The displayed frame, in pixels, at `size`.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected.
- `CameraSettingUnsupportedError`: `'binning_unsupported'`, this camera does not offer `size`, as `set_binning` refuses it.

**Outcomes by REST status**

- 422: [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError): `binning_unsupported`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="CameraAPI.frame_size"></a>
### `CameraAPI.frame_size`

```python
frame_size: FrameSize | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/frame_size`.  
Raises nothing.

The size of the frames the camera delivers, as it last reported or
took it, in pixels after binning; None when unknown.

<a id="CameraAPI.gain_db"></a>
### `CameraAPI.gain_db`

```python
gain_db: float | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/gain_db`.  
Raises nothing.

The gain in dB the camera last reported or took; None when unknown.

Under a continuous auto-gain arm the camera chooses its own gain,
and this is the one from before the arm until `read_gain_db`
reads the camera's.

<a id="CameraAPI.high_conversion_gain"></a>
### `CameraAPI.high_conversion_gain`

```python
high_conversion_gain: bool | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/high_conversion_gain`.  
Raises nothing.

Whether the camera's high conversion gain is on, as the camera last
took it; None when unknown, as after a value the camera refused. No
driver reads it back. A camera without the mode is at its standard
conversion gain: False.

<a id="CameraAPI.image_mode"></a>
### `CameraAPI.image_mode`

```python
image_mode: ImageMode  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/image_mode`.

The image mode captures are taken in: the saved one, which
`set_image_mode` writes. The camera holds no copy of a mode, only
the pixel format the mode chose (`pixel_format`).

**Raises**

- `ConfigurationDefectError`: `'scope_not_composed'`, no session bound this scope.

**Outcomes by REST status**

- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`

<a id="CameraAPI.line_noise_reduction"></a>
### `CameraAPI.line_noise_reduction`

```python
line_noise_reduction: bool | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/line_noise_reduction`.  
Raises nothing.

Whether the camera's line-noise filter is on, as the camera last took
it; None when unknown. No driver reads it back. A camera without the
filter reads unfiltered: False.

<a id="CameraAPI.lock_auto_gain"></a>
### `CameraAPI.lock_auto_gain`

```python
def lock_auto_gain(self) -> AutoGainLock
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/camera/lock_auto_gain`.  
Raises nothing.

Lock a standing continuous auto-gain arm and return the result.

The camera's auto loop chose an exposure and a gain no caller
asked for; the lock writes them back as manual values, so the next
frame is held to them like any manual setting. They are read from
the newest frame taken under the arm when the camera reports them,
else from the camera itself. The lock is one command on the camera's
lane, waited for. A caller leaving
auto-gain stores `stored_exposure_ms` / `gain_db` as the manual
setting; when no arm stands the result's `state` is None and
nothing was written. With no camera connected no arm can stand, and
that is the answer.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`

<a id="CameraAPI.pixel_alignment"></a>
### `CameraAPI.pixel_alignment`

```python
pixel_alignment: FrameSize  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/pixel_alignment`.  
Raises nothing.

Return the camera's deliverable frame-size granularity.

Every camera delivers the size asked for exactly, by acquiring the next
window up on its grid and cropping back, so the only constraint is even
sides, which a recording's encoding needs: 2 by 2.

**Returns**

FrameSize: The step each side of a delivered frame is a multiple of, in pixels.

<a id="CameraAPI.pixel_format"></a>
### `CameraAPI.pixel_format`

```python
pixel_format: str | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/pixel_format`.  
Raises nothing.

The pixel format the camera last reported or took (e.g. `'Mono12'`),
chosen by `set_image_mode`; None when unknown.

<a id="CameraAPI.read_binning"></a>
### `CameraAPI.read_binning`

```python
def read_binning(self) -> int
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_binning`.

Read the camera's binning factor from the camera.

Waits behind queued camera work, up to 170 s.

**Returns**

int: The factor, 1 or more.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: The camera did not answer the read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.read_black_level"></a>
### `CameraAPI.read_black_level`

```python
def read_black_level(self) -> float | None
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_black_level`.

Read the camera's black level from the camera.

Waits behind queued camera work, up to 170 s.

The value is the camera's own black level parameter, in the camera's
own units, as the vendors' EMVA 1288 sheets state it: on a Basler
body one unit moves the gray value by a model-specific step (0.0625 DN
at 12-bit depth on the daA3840), on an IDS body it is DN of the current
pixel format, on the FX2 it is the sensor's Row Black Target. The
offset it makes in DN is measured, not derived from it.

**Returns**

float | None: The black level; None when the camera reports none.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: The camera did not answer the read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.read_black_level_range"></a>
### `CameraAPI.read_black_level_range`

```python
def read_black_level_range(self) -> tuple[float, float] | None
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_black_level_range`.

Read the range `set_black_level` accepts, live, in the units of
`read_black_level`.

Waits behind queued camera work, up to 170 s.

The camera's own minimum and maximum for its current pixel format;
the range changes with the format. `set_black_level` refuses a value
outside it before anything reaches the camera.

Read live, never held: the range follows the pixel format.

**Returns**

tuple[float, float] | None: `(minimum, maximum)`; None when the camera has no black level setting. A camera holding its black level automatically still answers its range; `set_black_level` is then refused by the camera.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera has a black level setting and the read failed.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.read_exposure_ms"></a>
### `CameraAPI.read_exposure_ms`

```python
def read_exposure_ms(self) -> float
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_exposure_ms`.

Read the camera's exposure time from the camera, in milliseconds.

Waits behind queued camera work, up to 170 s.

**Returns**

float: The exposure.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: The camera did not answer the read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.read_frame_rate_fps"></a>
### `CameraAPI.read_frame_rate_fps`

```python
def read_frame_rate_fps(self) -> float | None
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_frame_rate_fps`.

Read from the camera the frame rate its current settings allow, in
frames per second.

Waits behind queued camera work, up to 170 s.

The camera's own figure: Basler's resulting acquisition frame rate,
IDS's AcquisitionFrameRate maximum, the simulator's pacing rate. The
FX2 reports none. It is what the camera says it can do, not what
reaches the host; what reaches the host is `delivered_rate`.

**Returns**

float | None: Frames per second; None when the camera reports none.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: The camera did not answer the read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.read_frame_size"></a>
### `CameraAPI.read_frame_size`

```python
def read_frame_size(self) -> FrameSize
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_frame_size`.

Read the size of the frames the camera delivers, from the camera.

Waits behind queued camera work, up to 170 s.

**Returns**

FrameSize: The delivered size, in pixels after binning.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: The camera did not answer the read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.read_gain_db"></a>
### `CameraAPI.read_gain_db`

```python
def read_gain_db(self) -> float
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_gain_db`.

Read the camera's gain from the camera, in dB.

Waits behind queued camera work, up to 170 s.

**Returns**

float: The gain.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: The camera did not answer the read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.read_pixel_format"></a>
### `CameraAPI.read_pixel_format`

```python
def read_pixel_format(self) -> str
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/camera/read_pixel_format`.

Read the camera's pixel format from the camera (e.g. `'Mono12'`).

Waits behind queued camera work, up to 170 s.

The format follows `set_image_mode`, which chooses it.

**Returns**

str: The format.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected; `'scope_disconnected'` after the scope's shutdown.
- `CameraReadFailedError`: The camera did not answer the read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.set_auto_exposure"></a>
### `CameraAPI.set_auto_exposure`

```python
def set_auto_exposure(self, mode: CameraAutoMode) -> None
```

Marks: sets [`auto_exposure`](#CameraAPI.auto_exposure); enters: `lane_call`.  
Route: `PUT /api/v1/scope/camera/auto_exposure`; it answers [`auto_exposure`](#CameraAPI.auto_exposure) as read after the write, not what this member returns.

Put the camera's auto-exposure in `mode`, and wait for it.

One command on the camera's lane, waited for; a write the camera
does not apply raises. With no camera connected, turning
auto-exposure off is satisfied, as a camera already in manual is;
so is turning off a mode a camera without hardware auto-exposure
never had, with nothing written.

**Args**

- `mode`: `CameraAutoMode.OFF` or `CONTINUOUS` (`'Off'` or `'Continuous'` on the wire).

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, for any other `mode`: a one-shot is not set here. Nothing is sent.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused the change or its driver raised from it (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the change is not known. Nothing is shown here.
- `CameraSettingUnsupportedError`: `'auto_exposure_unsupported'`, turning auto-exposure on for a camera without it.
- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, for turning auto-exposure on with no camera connected or one removed during the write; turning it off is satisfied either way.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError): `auto_exposure_unsupported`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.set_auto_gain"></a>
### `CameraAPI.set_auto_gain`

```python
def set_auto_gain(
    self,
    mode: CameraAutoMode,
    settings: AutoGainSettings | None = None,
    *,
    resume_after_capture: bool = True,
) -> None
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/camera/set_auto_gain`.

Put the camera's auto-gain in `mode`, and wait for it.

One command on the camera's lane, waited for. A write the camera
does not apply raises and records no arm. With no camera connected,
turning auto-gain off is satisfied, as a camera already in manual is;
so is turning off a mode a camera without hardware auto-gain never
had, with nothing written. The write is a raw one, which the next channel the
camera holds replaces; a channel's own auto-gain, which a capture of
that channel uses, is `ScopeSession.set_channel_settings`' `auto_gain`.

**Args**

- `mode`: `CameraAutoMode.CONTINUOUS` to arm auto-gain, or `OFF` (`'Continuous'` or `'Off'` on the wire). Continuous auto-gain runs the camera's exposure loop with it.
- `settings`: What the arm aims for and settles in; given with `CONTINUOUS`, and only with it.
- `resume_after_capture`: With `CONTINUOUS`, whether a capture that locks this arm re-arms it afterwards (live view) or leaves the camera at the locked values (a protocol step).

**Raises**

- `CameraSettingRejected`: `'camera_rejected'`, the camera refused the change or its driver raised from it (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the change is not known; `'camera_read_failed'`, the camera's range, which an arm's exposure ceiling is held to, could not be read, so nothing was sent. Nothing was recorded, and nothing is shown here.
- `CameraSettingUnsupportedError`: `'auto_gain_unsupported'`, turning auto-gain on for a camera without it.
- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, for turning auto-gain on with no camera connected or one removed during the write; turning it off is satisfied either way.
- `ArgumentRefusedError`: `'not_offered'`, a `mode` other than those two: a one-shot is not set here. `'missing_key'`, `CONTINUOUS` without `settings`; `'not_read'`, `OFF` with them. `'not_a_number'`, one of the settings is not a number; `'out_of_range'`, one is outside its range; `'gain_range_inverted'`, their minimum gain is above their maximum; `'not_offered'`, their `profile` is not an `AutoGainProfile`. Nothing is sent.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError): `auto_gain_unsupported`; [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`, `missing_key`, `not_read`, `out_of_range`, `gain_range_inverted`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.set_binning"></a>
### `CameraAPI.set_binning`

```python
def set_binning(self, size: int) -> FrameSize
```

Marks: sets [`binning`](#CameraAPI.binning); enters: `lane_call`, `guarded_write`.  
Route: `PUT /api/v1/scope/camera/binning`; it answers [`binning`](#CameraAPI.binning) as read after the write, not what this member returns.

Bin the camera by `size`, keep the framed region, and save both.

The one writer of the binning for every host. The framed region is
saved unbinned (`frame.native_width` / `frame.native_height`), so
a new binning divides that region by the new factor rather than
rescaling the last displayed size, and cycling the binning
round-trips. The binning goes first and the frame after it, because
the camera's frame limits depend on the binning in force; one caller
running both in order is what keeps a frame edit from being worked
out against a binning the camera has not reached.

**Args**

- `size`: The binning factor, one the camera offers (`ScopeCapabilities.camera_binning_sizes`).

**Returns**

The frame the camera delivers.

**Raises**

- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, a run, a diagnostic, a home or a recording holds the scope (a recording's frames and their pixel size follow the binning it started with). `'not_connected'`, naming the camera, with none connected or one removed during the write. Nothing is saved.
- `CameraSettingUnsupportedError`: `'binning_unsupported'`, this camera does not offer `size`. Nothing reaches the camera.
- `CameraSettingRejected`: The camera did not take the binning (nothing is saved) or the frame after it (the binning is saved, with the frame the camera reports holding at it, and no frame when it has never reported one): `'camera_rejected'`, it refused the write or its driver raised from it (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the write is not known; `'camera_read_failed'`, a read the write needs failed, so that write was not sent.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError): `binning_unsupported`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="CameraAPI.set_black_level"></a>
### `CameraAPI.set_black_level`

```python
def set_black_level(self, level: float) -> float | None
```

Marks: sets [`black_level`](#CameraAPI.black_level); enters: `lane_call`.  
Route: `PUT /api/v1/scope/camera/black_level`; it answers [`black_level`](#CameraAPI.black_level) as read after the write, not what this member returns.

Set the camera's black level, wait for it, and answer with the
value in effect.

See `read_black_level` for what the value means. The value holds
until the next connect, when the camera reloads its default user set.

A level past the range the camera reports for its current pixel
format is set at the range's end and told, as `set_gain_db`'s gain
is.

**Args**

- `level`: The black level, in the camera's own units for its current pixel format, at least 0.

**Returns**

float | None: The black level now in effect, which differs from the request when it was past the range or the camera snapped it. `None` when the camera took the write and its black level could not be read back, or when it reports none.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected or one removed during the write.
- `CameraSettingUnsupportedError`: `'black_level_unsupported'`, this camera has no black level setting (`capabilities.camera_supports_black_level` is False). Nothing reached the camera.
- `ArgumentRefusedError`: `'not_a_number'`, `level` is not a finite number; `'out_of_range'`, it is below 0. Nothing was sent to the camera.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused it, as a camera holding its black level automatically does, or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the level is not known; `'camera_read_failed'`, the camera did not answer whether it has a black level or its range, so nothing was sent.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError): `black_level_unsupported`; [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.set_exposure_ms"></a>
### `CameraAPI.set_exposure_ms`

```python
def set_exposure_ms(self, exposure_ms: float) -> float | None
```

Marks: sets [`exposure_ms`](#CameraAPI.exposure_ms); enters: `lane_call`.  
Route: `PUT /api/v1/scope/camera/exposure_ms`; it answers [`exposure_ms`](#CameraAPI.exposure_ms) as read after the write, not what this member returns.

Set the camera exposure time, wait for it, and answer with the
exposure in effect.

One command on the camera's lane, waited for, as `set_gain_db`
is; a write the camera does not apply raises. The write is a raw
one: afterwards the camera holds no channel's stored settings. A
channel's own exposure, which a capture of that channel uses, is its
stored setting (`ScopeSession.set_channel_settings(channel, exposure_ms=...)`).

An exposure past the camera's range now (`setting_limits`) is set
at the range's end and told, as `set_gain_db`'s gain is.

**Args**

- `exposure_ms`: The exposure time in milliseconds, above 0.

**Returns**

float | None: The exposure in milliseconds now in effect, which differs from the request when it was past the range or the camera quantized it. `None` when the camera took the write and its exposure could not be read back.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, the exposure is not a finite number; `'out_of_range'`, it is 0 or below. Nothing was sent to the camera.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused the exposure or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the exposure is not known; `'camera_read_failed'`, a read the write needs failed, the camera's range among them when its last read failed (`setting_limits`), so nothing was sent. It carries the words its reporter shows; nothing is shown here.
- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected or one removed during the write.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.set_frame_size"></a>
### `CameraAPI.set_frame_size`

```python
def set_frame_size(self, width: int, height: int) -> FrameSize
```

Marks: sets [`frame_size`](#CameraAPI.frame_size); enters: `lane_call`, `guarded_write`.  
Route: `PUT /api/v1/scope/camera/frame_size`; it answers [`frame_size`](#CameraAPI.frame_size) as read after the write, not what this member returns.

Frame the camera at `width` x `height` at the binning it holds, and save it.

The one writer of the frame for every host. The size is what the
person sees and captures (post-binning); the unbinned region it
implies is saved beside it. A size the camera already delivers is
not written again.

A side below the camera's minimum frame or above the scope's maximum
at the binning held (the sensor, or the model's smaller maximum,
`capabilities.camera_limits`) is set at that limit, and the call,
once the frame is saved, reports one `ValueClampedNotice`; an
undeclared end narrows nothing. A side floored only to the camera's
pixel grid is not told.

**Args**

- `width`: The frame's width in pixels, after binning.
- `height`: The frame's height in pixels, after binning.

**Returns**

The frame the camera delivers: the request, clamped to the limits, floored to even sides.

**Raises**

- `ArgumentRefusedError`: `'out_of_range'`, a side is 0 or below. Nothing reaches the camera or is saved.
- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, a run, a diagnostic, a home or a recording holds the scope (a recording's frames are fitted to the geometry it started with). `'not_connected'`, naming the camera, with none connected or one removed during the write. Nothing is saved.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused the frame or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the frame is not known; `'camera_read_failed'`, the camera did not answer its frame grid, so nothing was sent. Nothing is saved.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="CameraAPI.set_gain_db"></a>
### `CameraAPI.set_gain_db`

```python
def set_gain_db(self, gain_db: float) -> float | None
```

Marks: sets [`gain_db`](#CameraAPI.gain_db); enters: `lane_call`.  
Route: `PUT /api/v1/scope/camera/gain_db`; it answers [`gain_db`](#CameraAPI.gain_db) as read after the write, not what this member returns.

Set the camera gain, wait for it, and answer with the gain in effect.

The write is one command on the camera's lane: it waits for any
camera command already in flight, and returns once the camera has
taken the gain. A write the camera does not apply raises, so the
returned value is the success and a refusal cannot pass for one. The
write is a raw one: afterwards the camera holds no channel's stored
settings until a channel's are put on again, and a still taken
meanwhile, one naming a channel included, keeps the raw values and
records `held_channel` None. A channel's own gain, which a capture
of that channel uses, is its stored setting
(`ScopeSession.set_channel_settings(channel, gain_db=...)`).

A gain past the camera's range now (`setting_limits`) is set at
the range's end, and the clamp is told once the camera has taken it
(`ValueClampedNotice`), so the answer is the gain the camera runs.

**Args**

- `gain_db`: The gain in dB, at least 0.

**Returns**

float | None: The gain in dB now in effect, which differs from the request when it was past the range or the camera snapped it. `None` when the camera took the write and its gain could not be read back.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, the gain is not a finite number; `'out_of_range'`, it is below 0. Nothing was sent to the camera.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused the gain or its driver raised from the write (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the gain is not known; `'camera_read_failed'`, a read the write needs failed, the camera's range among them when its last read failed (`setting_limits`), so nothing was sent. It carries the words its reporter shows; nothing is shown here.
- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected or one removed during the write.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="CameraAPI.set_high_conversion_gain"></a>
### `CameraAPI.set_high_conversion_gain`

```python
def set_high_conversion_gain(self, enabled: bool) -> None
```

Marks: sets [`high_conversion_gain`](#CameraAPI.high_conversion_gain); enters: `lane_call`, `guarded_write`.  
Route: `PUT /api/v1/scope/camera/high_conversion_gain`; it answers [`high_conversion_gain`](#CameraAPI.high_conversion_gain) as read after the write, not what this member returns.

Turn the camera's high conversion gain on or off, then save it.

High conversion gain lowers the sensor's read-noise floor at the cost
of dynamic range. The one writer of `camera.high_conversion_gain`:
the setting is saved only once the camera took it, so the saved
settings never name a mode the camera is not in. Off on a camera
without the mode is its state, and is saved.

**Args**

- `enabled`: True for high conversion gain, False for low.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected or one removed during the write. Nothing is saved.
- `CameraSettingUnsupportedError`: `'high_conversion_gain_unsupported'`, on, for a camera without the mode. Nothing reaches the camera or is saved.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused it or its driver raised from it (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; `'camera_read_failed'`, the camera did not answer whether it has the mode, so nothing was sent. Nothing is saved.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError): `high_conversion_gain_unsupported`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="CameraAPI.set_image_mode"></a>
### `CameraAPI.set_image_mode`

```python
def set_image_mode(self, mode: ImageMode) -> None
```

Marks: sets [`image_mode`](#CameraAPI.image_mode); enters: `lane_call`, `guarded_write`.  
Route: `PUT /api/v1/scope/camera/image_mode`; it answers [`image_mode`](#CameraAPI.image_mode) as read after the write, not what this member returns.

Capture in `mode`: apply the camera format it needs, then save it.

The one writer of `image_mode` for every host. The mode names a
capture depth, and the format is chosen from the ones this camera
reports, so a sensor is never asked for a format it lacks; a pixel
format is set only this way, so a capture's depth and its save
policy agree. A camera that reports none (none is connected) has
nothing to apply; the mode is saved and bring-up applies it.

**Args**

- `mode`: The image mode, the capture depth and save encoding to use.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, `mode` is not an image mode. Nothing is applied or saved.
- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, a run, a diagnostic, a home or a recording holds the scope (a recording's frames are written at the depth it started with). `'not_connected'`, naming the camera, when it went away between the format query and the apply. Nothing is saved.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused the format or its driver raised from it (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took the format is not known; `'camera_read_failed'`, the camera did not answer which formats it offers, so nothing was sent. Nothing is saved, so captures are never tagged with a depth the camera is not delivering.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="CameraAPI.set_line_noise_reduction"></a>
### `CameraAPI.set_line_noise_reduction`

```python
def set_line_noise_reduction(self, enabled: bool) -> None
```

Marks: sets [`line_noise_reduction`](#CameraAPI.line_noise_reduction); enters: `lane_call`, `guarded_write`.  
Route: `PUT /api/v1/scope/camera/line_noise_reduction`; it answers [`line_noise_reduction`](#CameraAPI.line_noise_reduction) as read after the write, not what this member returns.

Turn the camera's line-noise filter on or off, then save it.

The one writer of `camera.line_noise_reduction`, saved only once
the camera took it, as `set_high_conversion_gain` is.

**Args**

- `enabled`: True to turn the filter on, False to turn it off.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected or one removed during the write. Nothing is saved.
- `CameraSettingUnsupportedError`: `'line_noise_reduction_unsupported'`, on, for a camera without the filter. Nothing reaches the camera or is saved.
- `CameraSettingRejected`: `'camera_rejected'`, the camera refused it or its driver raised from it (chained); `'camera_no_answer'`, it answered neither of two tries, so whether it took it is not known; `'camera_read_failed'`, the camera did not answer whether it has the filter, so nothing was sent. Nothing is saved.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`CameraSettingUnsupportedError`](#CameraSettingUnsupportedError): `line_noise_reduction_unsupported`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraSettingRejected`](#CameraSettingRejected): `camera_rejected`, `camera_no_answer`, `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="CameraAPI.setting_limits"></a>
### `CameraAPI.setting_limits`

```python
setting_limits: CameraSettingLimits | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/camera/setting_limits`.

The gain and exposure the camera takes now; no camera read.

Read from the camera at connect and after each change of its
readout (pixel format, binning, frame size, conversion gain,
line-noise reduction, and the restore that writes them), so it is
the range in force. Each setter clamps a value to it.

**Returns**

CameraSettingLimits | None: The range; None with no camera.

**Raises**

- `CameraReadFailedError`: `'camera_read_failed'`, the last read of the range failed; raised until a read succeeds.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`

<a id="DiagnosticsAPI"></a>
## `lumascope.DiagnosticsAPI`

Reached through `session.scope.diagnostics`; on the wire, `/api/v1/scope/diagnostics/`.  
Held in: [`Lumascope.diagnostics`](#Lumascope.diagnostics).

Reads for support and monitoring: the boards' identity, the camera's
link and temperatures, the host's USB devices.

Each answers while a run, a diagnostic or a home holds the scope: the
boards' identity is the one they reported when they connected, the
camera's reads are admitted on its lane whatever holds the scope, and
the USB census asks the host, not the scope.

| Member | Summary |
|---|---|
| [`led_info`](#DiagnosticsAPI.led_info) | The LED board's firmware and command set. |
| [`motor_info`](#DiagnosticsAPI.motor_info) | The motor board's identity. |
| [`read_camera_link`](#DiagnosticsAPI.read_camera_link) | Read the camera's link, live. |
| [`read_camera_temperatures_degc`](#DiagnosticsAPI.read_camera_temperatures_degc) | Get all camera temperature sensor readings. |
| [`read_usb_census`](#DiagnosticsAPI.read_usb_census) | Every device of each vendor a Lumascope is built from, on this host's USB bus, read now. |

<a id="DiagnosticsAPI.led_info"></a>
### `DiagnosticsAPI.led_info`

```python
led_info: LedBoardInfo  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/diagnostics/led_info`.  
Raises nothing.

The LED board's firmware and command set.

**Returns**

LedBoardInfo: Each field None when unknown, all of them with no board connected.

<a id="DiagnosticsAPI.motor_info"></a>
### `DiagnosticsAPI.motor_info`

```python
motor_info: MotorBoardInfo  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/diagnostics/motor_info`.  
Raises nothing.

The motor board's identity.

The identity the board reported when it connected, with no board
read: it is fixed for the life of a connection.

**Returns**

MotorBoardInfo: Each field None when unknown, all of them with no board connected -- none installed, or one lost since connect, whose cached identity no longer describes a board that is there.

<a id="DiagnosticsAPI.read_camera_link"></a>
### `DiagnosticsAPI.read_camera_link`

```python
def read_camera_link(self) -> CameraLink | None
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/diagnostics/read_camera_link`.

Read the camera's link, live.

Waits behind queued camera work, up to 170 s.

**Returns**

CameraLink | None: The link, each field None where the camera does not report it. None when no camera is connected, after the scope's shutdown too.

**Raises**

- `CameraReadFailedError`: `'camera_read_failed'`, a field the camera reports could not be read.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`

<a id="DiagnosticsAPI.read_camera_temperatures_degc"></a>
### `DiagnosticsAPI.read_camera_temperatures_degc`

```python
def read_camera_temperatures_degc(self) -> dict[str, float] | None
```

Marks: reads (changes nothing); enters: `lane_override`.  
Route: `GET /api/v1/scope/diagnostics/read_camera_temperatures_degc`.

Get all camera temperature sensor readings.

Waits behind queued camera work, up to 170 s.

**Returns**

dict[str, float] | None: Each sensor's temperature in degC, by the sensor's name, which is the camera's own (a Basler body's `'FpgaCore'`; `'Device'` on an IDS body with one sensor). Empty only for a camera with no temperature sensor (`capabilities.camera_reports_temperature` False). None when no camera is connected, after the scope's shutdown too: a read with no camera to describe. A temperature probe that failed as the camera came up does not stop the read, which is live.

**Raises**

- `CameraReadFailedError`: `'camera_read_failed'`, a camera is active and the read failed.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`

<a id="DiagnosticsAPI.read_usb_census"></a>
### `DiagnosticsAPI.read_usb_census`

```python
def read_usb_census(self) -> UsbBusCensus
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/diagnostics/read_usb_census`.  
Raises nothing.

Every device of each vendor a Lumascope is built from, on this host's USB bus, read now.

For each: where it is, the driver Windows bound to it and whether
Windows started it, the speed it negotiated and the best its port
can do, each layer the host can read; on Windows, every other
present device with a problem code too. The census bring-up logs,
read again, so a device plugged since is in it. Read without
elevation; takes no lane: it asks the host's device list, not the
scope. A simulated scope's is its own parts, never the host's. A
host whose device list cannot be read answers a census that says why.

<a id="IlluminationAPI"></a>
## `lumascope.IlluminationAPI`

Reached through `session.scope.illumination`; on the wire, `/api/v1/scope/illumination/`.  
Held in: [`Lumascope.illumination`](#Lumascope.illumination).

Illumination sub-API. Owns LED state, ownership tracking, and
listener registry.

| Member | Summary |
|---|---|
| [`add_led_listener`](#IlluminationAPI.add_led_listener) | Register a callback for LED state changes. |
| [`led_off`](#IlluminationAPI.led_off) | Turn off a channel's LED, and wait for it. |
| [`led_on`](#IlluminationAPI.led_on) | Turn on a channel's LED at the specified current, and wait for it. |
| [`led_states`](#IlluminationAPI.led_states) | Every LED address of the attached board, as the API holds it: no board is asked. |
| [`leds_off`](#IlluminationAPI.leds_off) | Turn off all LEDs, and wait for it. |
| [`remove_led_listener`](#IlluminationAPI.remove_led_listener) | Unregister an LED listener. |
| [`restore_led_state`](#IlluminationAPI.restore_led_state) | Restore LEDs to readings saved earlier, as one task on the IO lane, and wait. |

<a id="IlluminationAPI.add_led_listener"></a>
### `IlluminationAPI.add_led_listener`

```python
def add_led_listener(
    self,
    listener: Callable[[int, str | None, LedState, float | None], None],
) -> None
```

Marks: in-process; event: [`LedReading`](#LedReading).  
Raises nothing.

Register a callback for LED state changes.

The listener is called with the changed address's reading,
`(address, channel, state, illumination_ma)` as `LedReading`
holds them, whenever any LED address changes state. It fires from
the thread that caused the change, so listeners **must** hand any
UI work to their own UI thread.

**Args**

- `listener`: `callable(address: int, channel: str | None, state: LedState, illumination_ma: float | None)`

<a id="IlluminationAPI.led_off"></a>
### `IlluminationAPI.led_off`

```python
def led_off(self, channel: str) -> None
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/illumination/led_off`.

Turn off a channel's LED, and wait for it.

The channel is darkened at its LED's address. An off whose end state
already holds is satisfied with no write: a channel the API holds
dark, or any off with no LED controller and nothing believed lit. Only an off of a
channel believed lit asks for the controller.

**Args**

- `channel`: The channel to darken, by its name in this release.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel of this release, refused at the door whatever the scope is doing; nothing was sent.
- `HardwareCommandRefusedError`: `'not_connected'`, the channel is believed lit and no LED controller is connected to darken it; `'exclusive_activity_running'`, another activity holds the scope or the LEDs. Nothing was sent.
- `BoardNoReplyError`: the board did not answer; whether the LED is lit is unknown.
- `BoardPortFailedError`: the board's port failed during the write; the LED is believed as it was before the write.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="IlluminationAPI.led_on"></a>
### `IlluminationAPI.led_on`

```python
def led_on(self, channel: str, illumination_ma: float) -> float
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/illumination/led_on`.

Turn on a channel's LED at the specified current, and wait for it.

The channel is lit at its LED's address, as one command on the LED
board's lane, waited for. The board lights at the nearest current its step can
deliver, and a request above zero but below one step at one step;
that commanded current, not the request, is what is stored and
returned. A current above the attached board's maximum is lit at the
maximum and told once the light has landed (`ValueClampedNotice`).
0 mA leaves the channel on at 0 mA, which the board treats as off.
A channel lit for a capture of it is lit at its stored current, once
it is shown (`ScopeSession.show_channel`), by
`ScopeSession.light_shown_channel(True)`.

**Args**

- `channel`: The channel to light, by its name in this release.
- `illumination_ma`: The current in mA, 0 or above; one above the attached board's maximum is lit at the maximum.

**Returns**

The commanded current in mA.

**Raises**

- `ArgumentRefusedError`: `'channel_unknown'`, `channel` is not a channel of this release, refused at the door whatever the scope is doing; `'not_a_number'`, `illumination_ma` is not a finite number; `'out_of_range'`, it is below 0. Nothing was sent.
- `HardwareCommandRefusedError`: `'not_connected'` with no LED controller connected; `'not_on_this_scope'` for a channel whose LED this model does not drive; `'exclusive_activity_running'`, another activity holds the scope or the LEDs, or a manual recording runs and `illumination_ma` is above 0 mA while the LED is not lit above 0 mA (a recording keeps the light it started under; a lit LED's current may change). Nothing was sent.
- `BoardNoReplyError`: the board did not answer; whether the LED is lit is unknown.
- `BoardPortFailedError`: the board's port failed during the write; the LED is believed as it was before the write.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`, `out_of_range`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`, `activity_ended`
- 500: [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="IlluminationAPI.led_states"></a>
### `IlluminationAPI.led_states`

```python
led_states: tuple[LedReading, ...] | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/illumination/led_states`.  
Raises nothing.

Every LED address of the attached board, as the API holds it: no board is asked.

Every address is reported, whether or not the unit's identity
names it, so a lit address is never hidden by its missing name.

**Returns**

One reading per address, in address order, each named through the unit's identity. None when no LED board is installed (none came up, or after the scope's shutdown).

<a id="IlluminationAPI.leds_off"></a>
### `IlluminationAPI.leds_off`

```python
def leds_off(self) -> None
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/illumination/leds_off`.

Turn off all LEDs, and wait for it.

With an LED controller connected the board's all-off is written
whatever the API believes lit; without one, it is satisfied when
nothing is believed lit.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, a channel believed lit and no LED controller connected to darken it; `'exclusive_activity_running'`, a run, a diagnostic or a home holds the scope. Nothing was sent.
- `BoardNoReplyError`: the board did not answer; whether each LED is lit is unknown.
- `BoardPortFailedError`: the board's port failed during the write; each LED is believed as it was before the write.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="IlluminationAPI.remove_led_listener"></a>
### `IlluminationAPI.remove_led_listener`

```python
def remove_led_listener(
    self,
    listener: Callable[[int, str | None, LedState, float | None], None],
) -> None
```

Marks: in-process.  
Raises nothing.

Unregister an LED listener.

**Args**

- `listener`: A callable previously passed to `add_led_listener`. Silently ignores listeners that are not currently registered.

<a id="IlluminationAPI.restore_led_state"></a>
### `IlluminationAPI.restore_led_state`

```python
def restore_led_state(self, readings: tuple[LedReading, ...]) -> None
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/illumination/restore_led_state`.

Restore LEDs to readings saved earlier, as one task on the IO lane, and wait.

Turns off the addresses the readings do not have lit, then lights
the addresses they have lit at a positive current.

**Args**

- `readings`: What `led_states` answered when the state was saved.

**Raises**

- `HardwareCommandRefusedError`: `'exclusive_activity_running'`, another activity holds the scope or the LEDs, raised at the first channel it would change; or a manual recording runs and the readings light an LED not lit above 0 mA, raised before any change. `'not_connected'`, no LED controller is connected, or `'not_on_this_scope'`, before anything is written.
- `ArgumentRefusedError`: `'led_address_unknown'`, `'not_a_number'` or `'out_of_range'` for a light in the readings, before anything is written.
- `BoardNoReplyError`: the board did not answer a write; that channel is unknown and the writes after it are not made.
- `BoardPortFailedError`: the board's port failed during a write; that channel is believed as it was, and the writes after it are not made.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_on_this_scope`, `activity_ended`; [`ArgumentRefusedError`](#ArgumentRefusedError): `led_address_unknown`, `out_of_range`
- 500: [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="ImagingAPI"></a>
## `lumascope.ImagingAPI`

Reached through `session.scope.imaging`; on the wire, `/api/v1/scope/imaging/`.  
Held in: [`Lumascope.imaging`](#Lumascope.imaging).

Live frames: frame listeners, streaming on and off, the delivered
rate, and whether a frame counts after a change. A still is
`ScopeSession.capture_still`; the camera's settings are `CameraAPI`'s.

| Member | Summary |
|---|---|
| [`add_frame_listener`](#ImagingAPI.add_frame_listener) | Call `listener(frame)` with every frame the camera delivers. |
| [`changes_in_force`](#ImagingAPI.changes_in_force) | Whether every change recorded is in force, so a frame arriving now counts. |
| [`delivered_rate`](#ImagingAPI.delivered_rate) | Read the rate the camera delivered frames, and their bytes on the link. |
| [`disable_streaming`](#ImagingAPI.disable_streaming) | Stop camera streaming, and wait. |
| [`enable_streaming`](#ImagingAPI.enable_streaming) | Start the camera's live feed, and wait. |
| [`judge_frame`](#ImagingAPI.judge_frame) | Whether `frame` counts for each source's last change, as a capture waits on it. |
| [`read_streaming`](#ImagingAPI.read_streaming) | Whether the camera is currently acquiring frames. |
| [`recorded_changes`](#ImagingAPI.recorded_changes) | Each source's last recorded change, settled or not, by source. |
| [`remove_frame_listener`](#ImagingAPI.remove_frame_listener) | Remove a listener registered via `add_frame_listener`. |
| [`significant_bits`](#ImagingAPI.significant_bits) | The depth of the frames the camera delivers now, in bits. |

<a id="ImagingAPI.add_frame_listener"></a>
### `ImagingAPI.add_frame_listener`

```python
def add_frame_listener(
    self,
    listener: Callable[[Frame], None],
    name: str | None = None,
) -> None
```

Marks: in-process; event: [`FrameDelivered`](#FrameDelivered).

Call `listener(frame)` with every frame the camera delivers.

`frame` is the camera's `Frame` record. The listener runs on the
camera's delivery thread and must not block: hand heavy work to a
thread of your own. Each call has 24 ms. A listener that overruns
it 30 calls in a row, or raises 30 calls in a row, is removed and
reported once (`FrameHandlerRemovedError`).

The record is shared across all listeners, the preview and a
capture, and is read-only: `frame.image` refuses a write
(`ValueError`) and `frame.chunks` is a read-only mapping. Never
set the image writeable again: every other holder would see the
change. Draw on your own copy. Keeping the record is safe: no later
frame changes it.

Adding a listener already added is a no-op: its first name is kept.

**Args**

- `listener`: Called as `listener(frame)`.
- `name`: The listener's name in the log and in the report of its removal; None, the default, names it by its qualified name.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera. Nothing is registered.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="ImagingAPI.changes_in_force"></a>
### `ImagingAPI.changes_in_force`

```python
def changes_in_force(
    self,
    exclude_sources: tuple[FrameValiditySource, ...] = (),
) -> bool
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/imaging/changes_in_force`.  
Raises nothing.

Whether every change recorded is in force, so a frame arriving now counts.

The one answer to whether a frame would count: a capture's drain
ends on it, a recording waits on it before its first frame, and the
live view, a REST client and a plugin ask it, so none waits on
anything else: no frame is owed. It is
never a camera command.

**Args**

- `exclude_sources`: Sources whose changes are not waited for.

**Returns**

bool: True when a frame arriving now counts for every change.

<a id="ImagingAPI.delivered_rate"></a>
### `ImagingAPI.delivered_rate`

```python
delivered_rate: DeliveredRate  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/imaging/delivered_rate`.  
Raises nothing.

Read the rate the camera delivered frames, and their bytes on the link.

Measured over the last second from the frames every driver stores,
in every host, so it is the camera's rate whether a display is
drawing, paused or absent. A window older than two checks -- the
camera stopped streaming, was disconnected, or the check stopped --
reads 0, never the last rate seen.

**Returns**

DeliveredRate: Frames and link bytes per second; both 0 when nothing was delivered in the last window.

<a id="ImagingAPI.disable_streaming"></a>
### `ImagingAPI.disable_streaming`

```python
def disable_streaming(self) -> None
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/imaging/disable_streaming`.  
Raises nothing.

Stop camera streaming, and wait.

After this, `ScopeSession.capture_still` is refused
`'camera_not_streaming'` until `enable_streaming`. Satisfied with
no camera connected: nothing is streaming. Dispatched as
`enable_streaming` is.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`

<a id="ImagingAPI.enable_streaming"></a>
### `ImagingAPI.enable_streaming`

```python
def enable_streaming(self) -> None
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/imaging/enable_streaming`.

Start the camera's live feed, and wait.

The scope's bring-up starts the feed; this restarts one that was
stopped (`disable_streaming`) and leaves one already running as it
is. A start the camera does not take with the device still present
raises its fault (`CameraStreamStartFailedError`, with the camera
library's words), the camera left connected and not streaming; a
later call tries again. The start is one command on the camera's
lane, waited for up to 30 s, since a start has been measured near
11 s on a Pylon body.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, naming the camera, with none connected or one the start finds removed.
- `CameraStreamStartFailedError`: the camera did not take the start with the device still present; the camera is left connected and not streaming.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`CameraStreamStartFailedError`](#CameraStreamStartFailedError): `camera_stream_start_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="ImagingAPI.judge_frame"></a>
### `ImagingAPI.judge_frame`

```python
def judge_frame(self, frame: Frame) -> tuple[Judgment, ...]
```

Marks: in-process.  
Raises nothing.

Whether `frame` counts for each source's last change, as a capture waits on it.

The one decision, asked of every change
recorded so far (gain, exposure, black level, LED, a move, ...), by
each change's source's count (`capabilities.frame_rules`): a
capture's record carries it for the frame it returns, and a frame
listener can ask it of any frame it receives. Each `Judgment`
carries the change it was judged against: the last frame the driver
had been handed when it was recorded, when it was recorded, its rule,
the frames it needed and who counted them, and for a move when its
axis settled.

**Args**

- `frame`: A frame the camera delivered (a frame listener's `Frame`).

<a id="ImagingAPI.read_streaming"></a>
### `ImagingAPI.read_streaming`

```python
def read_streaming(self) -> bool
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/imaging/read_streaming`.

Whether the camera is currently acquiring frames.

Queries the driver directly, unlike the scope's connected parts
(`unconnected_parts`), which read each driver's connection flag
and ask the camera nothing. False when no camera is attached, or
one its driver declared removed.

**Raises**

- `CameraReadFailedError`: The camera did not answer its grab state, a camera pulled during the read included; the next ask of a pulled camera answers False.

**Outcomes by REST status**

- 500: [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`

<a id="ImagingAPI.recorded_changes"></a>
### `ImagingAPI.recorded_changes`

```python
def recorded_changes(self) -> dict[FrameValiditySource, Change]
```

Marks: in-process.  
Raises nothing.

Each source's last recorded change, settled or not, by source.

What a frame is judged against (`judge_frame`): when the change was
recorded, the last frame the driver had been handed then, its rule,
and for a move when its axis settled. A change stays its source's until the
next one replaces it.

<a id="ImagingAPI.remove_frame_listener"></a>
### `ImagingAPI.remove_frame_listener`

```python
def remove_frame_listener(self, listener: Callable[[Frame], None]) -> None
```

Marks: in-process.  
Raises nothing.

Remove a listener registered via `add_frame_listener`.

No new call reaches the handler once this returns (a call already
running completes), whatever the camera driver does: the wrapper is
marked removed before the driver is asked, so a driver that fails to
unregister it goes on calling a wrapper that no longer calls through.
No-op when the listener was never registered.

**Args**

- `listener`: The listener given to `add_frame_listener`.

<a id="ImagingAPI.significant_bits"></a>
### `ImagingAPI.significant_bits`

```python
significant_bits: int  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/imaging/significant_bits`.

The depth of the frames the camera delivers now, in bits.

12 for a 12-bit pixel format, 8 for an 8-bit one; it follows
`set_image_mode`, answered from the pixel format the camera last
reported or took, with no camera read. A frame states its own
(`Frame.significant_bits`), and so does a summed still
(`CapturedStill.significant_bits`). The deepest the camera offers
is `capabilities.camera_max_significant_bits`.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'`, the scope has no camera connected, so no frames have a depth.

**Outcomes by REST status**

- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="MotionAPI"></a>
## `lumascope.MotionAPI`

Reached through `session.scope.motion`; on the wire, `/api/v1/scope/motion/`.  
Held in: [`Lumascope.motion`](#Lumascope.motion).

The stage (X and Y), focus (Z) and turret: moves, homes and positions.

X, Y and Z are in um, a plate position in mm (`move_to_plate`,
`move_to_well`), the turret by slot. A move's `start_*` form returns
an `Operation` to wait on or stop (over REST, a job); its blocking
form, `move_*` or `home`, waits and is in-process only.
`stop_motion` stops every axis and ends the live run.

| Member | Summary |
|---|---|
| [`add_position_listener`](#MotionAPI.add_position_listener) | Register a callback for position/state changes on a stage axis: X, Y or Z. |
| [`add_turret_listener`](#MotionAPI.add_turret_listener) | Register a callback for each change of the turret's state or slot. |
| [`axes_without_position`](#MotionAPI.axes_without_position) | Which of this scope's axes do not know their position, and why. |
| [`axis_limits`](#MotionAPI.axis_limits) | Get the travel limits for an axis, in um. |
| [`axis_positions`](#MotionAPI.axis_positions) | Every stage axis's state and its position, or None where the position is not known. |
| [`home`](#MotionAPI.home) | Home the given axis set, and wait for it. |
| [`start_home`](#MotionAPI.start_home) | Start the home `home` runs, without waiting for it; returns its `Operation`. |
| [`jog_step_um`](#MotionAPI.jog_step_um) | The jog step for `axis` under the active objective. |
| [`move_to_plate`](#MotionAPI.move_to_plate) | Move X and Y to `at` on the selected plate, and return once they have arrived. |
| [`start_move_to_plate`](#MotionAPI.start_move_to_plate) | Start X and Y moving to `at` on the selected plate; return the started moves. |
| [`move_to_plate_nearest`](#MotionAPI.move_to_plate_nearest) | Move X and Y to `at` on the selected plate, or as near it as the stage reaches; return where they went, once arrived. |
| [`start_move_to_plate_nearest`](#MotionAPI.start_move_to_plate_nearest) | Start X and Y moving to `at` on the selected plate, or as near it as the stage reaches; return the started moves. |
| [`move_to_well`](#MotionAPI.move_to_well) | Move X and Y to the center of `well` on the selected plate, and return once they have arrived. |
| [`start_move_to_well`](#MotionAPI.start_move_to_well) | Start X and Y moving to the center of `well` on the selected plate; return the started moves. |
| [`move_turret`](#MotionAPI.move_turret) | Move the turret to a slot, and wait for it; a turret already there is not moved. |
| [`start_move_turret`](#MotionAPI.start_move_turret) | Start the turret change `move_turret` makes, without waiting for it; returns its `Operation`. |
| [`move_xy`](#MotionAPI.move_xy) | Move X and Y to a place, in um, each that is given, and return once they have arrived. |
| [`start_move_xy`](#MotionAPI.start_move_xy) | Start X and Y moving to a place, in um, each that is given; return the started moves. |
| [`move_xy_by`](#MotionAPI.move_xy_by) | Move X and Y by a distance, in um, each that is given, and return once they have arrived. |
| [`start_move_xy_by`](#MotionAPI.start_move_xy_by) | Start X and Y moving by a distance, in um, each that is given; return the started moves. |
| [`move_z`](#MotionAPI.move_z) | Move Z to a place, in um, and return once it has arrived. |
| [`start_move_z`](#MotionAPI.start_move_z) | Start Z moving to a place, in um; return the started move. |
| [`move_z_by`](#MotionAPI.move_z_by) | Move Z by a distance, in um, and return once it has arrived. |
| [`start_move_z_by`](#MotionAPI.start_move_z_by) | Start Z moving by a distance, in um; return the started move. |
| [`positions_to_keep`](#MotionAPI.positions_to_keep) | The positions of `axes`, each one an axis at rest whose reference is known. |
| [`read_interlocks`](#MotionAPI.read_interlocks) | The stage's hardware interlocks open now (`'lid_open'`, `'stage_unpowered'`). |
| [`remove_position_listener`](#MotionAPI.remove_position_listener) | Unregister a position listener. |
| [`remove_turret_listener`](#MotionAPI.remove_turret_listener) | Unregister a turret listener. |
| [`set_precision_mode`](#MotionAPI.set_precision_mode) | Set Z's precision mode: how tightly the focus motor stops. |
| [`start_center_on`](#MotionAPI.start_center_on) | Start X and Y moving so a point of the camera's frame comes to its center; return the started moves. |
| [`start_jog`](#MotionAPI.start_jog) | Start `axis` moving by `steps` of the active objective's jog step; return the started move. |
| [`stop_motion`](#MotionAPI.stop_motion) | Stop all in-flight motor moves. |
| [`target_positions`](#MotionAPI.target_positions) | The target of every stage axis the scope has a position for (where it is commanded to go), by axis name, in um. |
| [`turret_status`](#MotionAPI.turret_status) | The turret's state and the slot in the light path, read together; None on a scope with no turret. |
| [`wait_until_finished_moving`](#MotionAPI.wait_until_finished_moving) | Block until every axis moving now has stopped; raise if one did not stop well. |

<a id="MotionAPI.add_position_listener"></a>
### `MotionAPI.add_position_listener`

```python
def add_position_listener(
    self,
    listener: Callable[[StageAxis, AxisPosition], None],
) -> None
```

Marks: in-process; event: [`PositionChanged`](#PositionChanged).  
Raises nothing.

Register a callback for position/state changes on a stage axis: X, Y or Z.

The listener is called with `(axis, AxisPosition)` whenever the
position cache or axis state changes: the axis's state and its
polled position as `axis_positions` answers them then, from the
same snapshot -- not the target, and no position (None) while the
axis is HOMING or UNKNOWN. The turret's changes go to
`add_turret_listener`. It fires from the thread that caused the
change (IO executor, motion monitor, etc.), so listeners **must**
hand any UI work to their own UI thread.

**Args**

- `listener`: `callable(axis: StageAxis, at: AxisPosition)`

<a id="MotionAPI.add_turret_listener"></a>
### `MotionAPI.add_turret_listener`

```python
def add_turret_listener(self, listener: Callable[[TurretStatus], None]) -> None
```

Marks: in-process; event: [`TurretChanged`](#TurretChanged).  
Raises nothing.

Register a callback for each change of the turret's state or slot.

The listener is called with the `TurretStatus` that
`turret_status` answers then: on each change of the turret's state
(homing, moving, idle, unknown), on each read the motion monitor
makes of it while it turns, and once the slot a turret command
reached is recorded, which is after the turret says idle. It fires
from the thread that caused the change, so listeners **must**
hand any UI work to their own UI thread. Never called on a
scope with no turret.

**Args**

- `listener`: `callable(at: TurretStatus)`

<a id="MotionAPI.axes_without_position"></a>
### `MotionAPI.axes_without_position`

```python
axes_without_position: dict[Axis, AxisState]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/axes_without_position`.  
Raises nothing.

Which of this scope's axes do not know their position, and why.

The question a run asks before it starts and before each capture:
every run moves every axis the scope has, and an image taken where
an axis is not known is saved with a position that is not true.
Each axis is answered with its own state because the two causes
need different words -- a HOMING axis is about to know, and its
user should wait; an UNKNOWN one has lost its reference, and its
user must home.

A caller whose move is optional asks here and skips the move, in
place of provoking the refusal. A HOMING axis is answered here,
since its reference is still being established, though a move lets
it drive so the home can finish.

A scope with no axes answers nothing: it has no position to lose,
so nothing about it is unknown.

**Returns**

dict[Axis, AxisState]: Axis to its state (`AxisState.UNKNOWN` or `AxisState.HOMING`) for every axis whose position is not known, in the scope's axis order. Empty when every axis knows its position. Every axis, UNKNOWN, with the motor board lost.

<a id="MotionAPI.axis_limits"></a>
### `MotionAPI.axis_limits`

```python
def axis_limits(self, axis: Axis) -> AxisLimits | None
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/axis_limits`.

Get the travel limits for an axis, in um.

**Args**

- `axis`: Axis name ("X", "Y", "Z", or "T").

**Returns**

The travel moves are refused against, or `None` if the axis has no configured limits (typical for the turret T axis). Callers must handle the None case.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, `axis` is no axis name.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no such axis; an axis the scope does not have has no travel to answer with.

**Outcomes by REST status**

- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="MotionAPI.axis_positions"></a>
### `MotionAPI.axis_positions`

```python
axis_positions: dict[StageAxis, AxisPosition]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/axis_positions`.  
Raises nothing.

Every stage axis's state and its position, or None where the position is not known.

One snapshot: the state and the cache are read together, so a
caller writing a position into a file cannot pair a number with a
state that changed between two reads. An axis is answered with a
position only while it is IDLE or MOVING; UNKNOWN and HOMING
answer None whatever the cache holds, because the cache keeps the
last number an axis reported after its reference is lost. X, Y and
Z, in um; the turret has a slot, not a position (`turret_status`).
With the motor board lost every axis is UNKNOWN, with no position.
No serial I/O.

**Returns**

dict[StageAxis, AxisPosition]: Stage axis to (state, position), in the scope's axis order.

<a id="MotionAPI.home"></a>
### `MotionAPI.home`

```python
def home(self, axis: HomeTarget = HomeTarget.ALL, put_back: bool | None = None) -> None
```

Marks: in-process; enters: `lane_call`.

Home the given axis set, and wait for it.

Returns only when the home established a reference: every homed
axis has a known position (for `'ALL'`, the axes the board has).
A home leaves the axes where the firmware's home ends them -- for
`'ALL'`, each axis at the position after home its board's
configuration sets, which differs by model (on the LS850, Z at
4000 um and the stage at the middle of its travel), or Z at 0 on a
scope with no XY stage; for `'Z'`, Z at 0, the bottom; the turret
on slot 1 -- unless it puts back: then the turret returns to the slot
it was on and Z to its target, each only when its position was
known before the home. Nothing is put back while any axis of the
scope has no known position. X and Y are never put back.
The API sets no time limit on the wait: the home ends when the board
ends it, which bounds each of its phases and halts when one runs out,
or when the driver stops waiting for a board that has stopped
answering; either ends it in `HomingFaultError`.

While it runs, the home holds the scope as a run does: every other
request to the scope is refused, naming the home, until it ends.
Asked by an activity that already holds the scope (a diagnostic), it
runs as that activity's work and takes no claim of its own.

**Args**

- `axis`: `'Z'` homes the Z axis only. `'T'` homes the turret (parks Z at 0, homes T, restores Z), and is refused while any axis has no known position, since its park is a move. `'ALL'` (default) homes every axis the board has; the firmware routine homes Z, then T, then X/Y. `'ALL'` and `'Z'` run whatever the axes' state.
- `put_back`: Whether the home puts the turret and Z back; None (default) as the stored setting `motion.restore_after_home` says, read when the home is asked.

**Raises**

- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread; nothing was started (`start_home` is the form for a button).
- `ArgumentRefusedError`: `'not_offered'`, `axis` is not `'Z'`, `'T'` or `'ALL'`; nothing was asked of the scope.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller, or no Z or turret to home; `'exclusive_activity_running'`, a run, a diagnostic or a recording holds the scope; `'home_in_flight'`, a home asked earlier, by any caller, has not ended; `'lid_open_before_motion'`, the stage's lid is open, or `'stage_unpowered_before_motion'`, the stage has no power, and nothing moves. After a home that succeeded, the put-back's move refused before it drove (`'lid_open_before_motion'`, `'monitor_ended'`). For `'T'`, the Z park before the turret's home refused before Z moved (`'monitor_ended'`, or an interlock reason), the turret as it was.
- `HomingFaultError`: the home was driven and did not establish a reference: `'driver_failed'`, the driver raised; `'board_lost'`, the motor board is no longer connected; `'position_unread_after_move'`, a homed axis's position could not be read; `'lid_open'`, the lid was opened while the home moved. The axes it names are UNKNOWN.
- `HomingStoppedError`: a Stop ended the home. The axes it names are UNKNOWN; none, when the Stop landed before the home was driven.
- `AxisStateUnknownError`: for `'T'`, an axis of the scope has no known position; nothing was driven. `'ALL'` recovers it.
- `MoveFaultError`: for `'T'`, `'driver_failed'`, the board did not take a command; or the Z park before the turret's home or the Z restore after it did not arrive and Z is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`. The turret keeps its state and slot when it was never driven, else it is UNKNOWN. A park refused before Z moved is a `HardwareCommandRefusedError`, above. After a home that succeeded, the put-back's turret change or Z move did not arrive; every homed axis keeps the position the home established.
- `MoveStoppedError`: for `'T'`, `'stopped'`, a Stop ended the Z park or the Z restore, or `'lid_open_mid_move'`, the lid was opened while Z moved, the turret as for `MoveFaultError`; or either ended the put-back after a home that succeeded, every homed axis keeping the position the home established. The home holds the scope, so no other move takes Z from it.
- `ConfigurationDefectError`: `'scope_not_composed'`, `put_back` is None on a scope no session composes, which has no setting to read; nothing was asked of the scope.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `home_in_flight`, `lid_open_before_motion`, `stage_unpowered_before_motion`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`HomingStoppedError`](#HomingStoppedError): `stopped`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`
- [`HomingFaultError`](#HomingFaultError): `driver_failed`, `board_lost`, `position_unread_after_move`, `lid_open`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_home"></a>
### `MotionAPI.start_home`

```python
def start_home(
    self,
    axis: HomeTarget = HomeTarget.ALL,
    put_back: bool | None = None,
) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_submit`.  
Route: `POST /api/v1/scope/motion/start_home`.

Start the home `home` runs, without waiting for it; returns its `Operation`.

For a caller that must not block for the length of a home -- a
button. The home is asked, and refused or put on the io lane, before
this returns, so a second home asked while this one is in flight is
refused at once rather than queued behind it. The operation is done
once the home has released the scope, with what `home` would have
returned or raised; its `stop()` is `stop_motion` while the home
drives, refused `'home_not_stoppable'` on a board that cannot stop
a home, and nothing once the home has ended.

**Args**

- `axis`: What to home: `'Z'`, `'T'` (the turret) or `'ALL'`, every axis the scope has.
- `put_back`: Whether the home puts the turret and Z back, as for `home`.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, `axis` is not `'Z'`, `'T'` or `'ALL'`; nothing was asked of the scope.
- `HardwareCommandRefusedError`: `'home_in_flight'`, while a home asked earlier has not ended; or the home was refused as `home` is refused.
- `ConfigurationDefectError`: `'scope_not_composed'`, as for `home`.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `home_in_flight`, `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`

<a id="MotionAPI.jog_step_um"></a>
### `MotionAPI.jog_step_um`

```python
def jog_step_um(self, axis: StageAxis, coarse: bool) -> float
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/jog_step_um`.

The jog step for `axis` under the active objective.

A jog's size scales with the objective, so the active objective's
record answers: `jog_z_coarse_um` / `jog_z_fine_um` for Z,
`jog_xy_coarse_um` / `jog_xy_fine_um` for X and Y, the units
`move_xy_by` and `move_z_by` take.

**Args**

- `axis`: The axis to jog: `'X'`, `'Y'` or `'Z'`.
- `coarse`: True for the coarse step, False for the fine one.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, `axis` is not 'X', 'Y' or 'Z': the turret has no jog.
- `ObjectiveUnknownError`: The objective in the light path is unknown; no step is guessed, so nothing should move. On a turret scope `'slot_unknown'`, `'slot_unassigned'` or `'not_in_catalog'`: the slot in the light path is not known, has no objective, or has one the catalog lacks. Without a turret `'none_selected'`: no objective has been confirmed.

**Outcomes by REST status**

- 409: [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`

<a id="MotionAPI.move_to_plate"></a>
### `MotionAPI.move_to_plate`

```python
def move_to_plate(self, at: PlateLocation) -> None
```

Marks: in-process; enters: `lane_call`.

Move X and Y to `at` on the selected plate, and return once they have arrived.

`start_move_to_plate` followed by its operation's `result()`.

**Args**

- `at`: Where X and Y go, in mm on the selected plate; an axis that is None is left where it is.

**Raises**

- `ArgumentRefusedError`: `'plate_frame_axis'` or `'not_a_number'`, as `start_move_to_plate`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'lid_open_before_motion'` or `'monitor_ended'`, as `start_move_to_plate`.
- `PositionOutOfRangeError`: As `start_move_to_plate`.
- `AxisStateUnknownError`: As `start_move_to_plate`.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first.
- `MotorStopFailedError`: as `start_move_to_plate`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_move_to_plate`. Nothing was driven.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `plate_frame_axis`, `not_a_number`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_to_plate"></a>
### `MotionAPI.start_move_to_plate`

```python
def start_move_to_plate(self, at: PlateLocation) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_move_to_plate`.

Start X and Y moving to `at` on the selected plate; return the started moves.

`at` is in mm from the plate's top-left, at the live stage
offset. An axis that
is None is left where it is, a move under way on it included, so a
caller moving X alone leaves Y alone. The axes given are asked once
whether they know their position and are started on one task of the
IO lane, so a capture asked meanwhile never takes the new X at the
old Y. Each is checked against the plate positions
this stage can reach, and refused in mm, before either moves.

**Args**

- `at`: Where X and Y go, in mm on the selected plate; an axis that is None is left where it is.

**Returns**

One `Operation` for the moves started, done once every one is; its `result()` raises the first move's raise, as `start_move_xy`'s does. With no axis given nothing moves and it is done at once.

**Raises**

- `ArgumentRefusedError`: `'plate_frame_axis'`, a Z given: a plate position has no Z; `'not_a_number'`, an axis given is not a finite number. Nothing was submitted.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no such axis; `'lid_open_before_motion'`, the stage's lid is open; `'monitor_ended'`, the motion monitor has ended. Nothing was driven.
- `PositionOutOfRangeError`: `'position_out_of_range'`, an axis given is outside the plate positions this stage can reach, in plate mm. Nothing was driven.
- `AxisStateUnknownError`: An axis given does not know its position. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; `'board_lost'`, the board is no longer connected. When it is Y's, the X already driving is stopped first, by one STOP that withholds no move asked before it, and waited on until it settles.
- `MotorStopFailedError`: Y's command failed after X was driven, and the board did not take that STOP or X did not settle after it.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `plate_frame_axis`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.move_to_plate_nearest"></a>
### `MotionAPI.move_to_plate_nearest`

```python
def move_to_plate_nearest(self, at: PlateLocation) -> PlateLocation
```

Marks: in-process; enters: `lane_call`.

Move X and Y to `at` on the selected plate, or as near it as the stage reaches; return where they went, once arrived.

`start_move_to_plate_nearest` followed by its operation's `result()`.

**Args**

- `at`: Where X and Y go, in mm on the selected plate; an axis that is None is left where it is.

**Returns**

The point on the plate the stage went to, in mm; an axis not given is None.

**Raises**

- `ArgumentRefusedError`: `'plate_frame_axis'` or `'not_a_number'`, as `start_move_to_plate`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'lid_open_before_motion'` or `'monitor_ended'`, as `start_move_to_plate`.
- `AxisStateUnknownError`: As `start_move_to_plate`.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first.
- `MotorStopFailedError`: as `start_move_to_plate`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_move_to_plate_nearest`. Nothing was driven.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `plate_frame_axis`, `not_a_number`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_to_plate_nearest"></a>
### `MotionAPI.start_move_to_plate_nearest`

```python
def start_move_to_plate_nearest(self, at: PlateLocation) -> Operation[PlateLocation]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_move_to_plate_nearest`.

Start X and Y moving to `at` on the selected plate, or as near it as the stage reaches; return the started moves.

For a point a person picks on a picture of the plate, which is
drawn wider than the stage reaches: each axis given whose target is
outside its travel goes to the nearer travel limit instead of being
refused, and the API log states the point asked and the point used.
Every other refusal is `start_move_to_plate`'s. A typed position,
a bookmark or a protocol step means that place and is refused when
the stage cannot reach it (`start_move_to_plate`).

**Args**

- `at`: Where X and Y go, in mm on the selected plate; an axis that is None is left where it is.

**Returns**

One `Operation` for the moves started, done once every one is; its `result()` is the point on the plate the stage went to, in mm, an axis not given None, or raises the first move's raise, as `start_move_to_plate`'s does.

**Raises**

- `ArgumentRefusedError`: `'plate_frame_axis'` or `'not_a_number'`, as `start_move_to_plate`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'lid_open_before_motion'` or `'monitor_ended'`, as `start_move_to_plate`.
- `AxisStateUnknownError`: As `start_move_to_plate`.
- `MoveFaultError`: `'driver_failed'` or `'board_lost'`, as `start_move_to_plate`.
- `MotorStopFailedError`: as `start_move_to_plate`.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `plate_frame_axis`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.move_to_well"></a>
### `MotionAPI.move_to_well`

```python
def move_to_well(self, well: str) -> None
```

Marks: in-process; enters: `lane_call`.

Move X and Y to the center of `well` on the selected plate, and return once they have arrived.

`start_move_to_well` followed by its operation's `result()`.

**Args**

- `well`: The well's label on the selected plate, such as `'A1'`.

**Raises**

- `ArgumentRefusedError`: `'well_unknown'`, as `start_move_to_well`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'lid_open_before_motion'` or `'monitor_ended'`, as `start_move_to_plate`.
- `PositionOutOfRangeError`: As `start_move_to_plate`.
- `AxisStateUnknownError`: As `start_move_to_plate`.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first.
- `MotorStopFailedError`: as `start_move_to_plate`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_move_to_well`. Nothing was driven.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `well_unknown`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_to_well"></a>
### `MotionAPI.start_move_to_well`

```python
def start_move_to_well(self, well: str) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_move_to_well`.

Start X and Y moving to the center of `well` on the selected plate; return the started moves.

`well` is the label the plate gives it (`'A1'`, `'H12'`),
read from the plate selected when the move is on the lane, so the
plate the well is found on is the plate the move converts on.
Otherwise as `start_move_to_plate` for both axes.

**Args**

- `well`: The well's label on the selected plate, such as `'A1'`.

**Raises**

- `ArgumentRefusedError`: `'well_unknown'`, the selected plate has no well of that label (a plate with no wells has none). Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'lid_open_before_motion'` or `'monitor_ended'`, as `start_move_to_plate`.
- `PositionOutOfRangeError`: As `start_move_to_plate`.
- `AxisStateUnknownError`: As `start_move_to_plate`.
- `MoveFaultError`: `'driver_failed'` or `'board_lost'`, as `start_move_to_plate`.
- `MotorStopFailedError`: as `start_move_to_plate`.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `well_unknown`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.move_turret"></a>
### `MotionAPI.move_turret`

```python
def move_turret(self, slot: int, restore_z: bool = True) -> None
```

Marks: in-process; enters: `lane_call`.

Move the turret to a slot, and wait for it; a turret already there is not moved.

Three moves -- the Z park, the turret move itself and the Z restore
-- each judged as every move is, so the wait sets no time limit of
its own.

**Args**

- `slot`: The turret slot, 1 to 4.
- `restore_z`: True to put Z back where it was before the park once the turret has arrived; False for a caller that sets Z next anyway, such as a protocol step moving to its own Z.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no turret, refused before Z is parked, with nothing driven or recorded; or `'exclusive_activity_running'`, a run, a diagnostic, a home or a recording holds the scope (a recording's frames carry the pixel size of the objective it started with).
- `AxisStateUnknownError`: The turret position is unknown.
- `PositionOutOfRangeError`: The slot is not a whole number 1 to 4.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or the Z park, the turret move or the Z restore did not arrive and its axis is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`. The slot is unknown afterwards, whichever of the three it was.
- `MoveStoppedError`: `'stopped'`, a stop ended one of the three; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took its axis first. The slot is unknown afterwards.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread; nothing was started.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_turret"></a>
### `MotionAPI.start_move_turret`

```python
def start_move_turret(self, slot: int, restore_z: bool = True) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_submit`.  
Route: `POST /api/v1/scope/motion/start_move_turret`.

Start the turret change `move_turret` makes, without waiting for it; returns its `Operation`.

For a caller that must not block for the three moves of a turret
change -- a button. The change is refused, or put on the io lane,
before this returns. The operation is done once the change has ended,
with what `move_turret` would have returned or raised; its
`stop()` is `stop_motion` until the change has ended, and nothing
after: a stop asked before the change reached the lane withholds it.

**Args**

- `slot`: The turret slot, 1 to 4.
- `restore_z`: As for `move_turret`.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no turret; or `'exclusive_activity_running'`, a run, a diagnostic, a home or a recording holds the scope. Nothing was driven.
- `PositionOutOfRangeError`: The slot is not a whole number 1 to 4. Nothing was driven.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="MotionAPI.move_xy"></a>
### `MotionAPI.move_xy`

```python
def move_xy(
    self,
    x_um: float | None = None,
    y_um: float | None = None,
    ignore_limits: bool = False,
) -> None
```

Marks: in-process; enters: `lane_call`.

Move X and Y to a place, in um, each that is given, and return once they have arrived.

`start_move_xy` followed by its operation's `result()`.

**Args**

- `x_um`: Where X goes, in um on the stage; None leaves X as it is.
- `y_um`: Where Y goes, in um on the stage; None leaves Y as it is.
- `ignore_limits`: True to drive past the configured travel, never past the motor's safety limit. In-process only: a wire request that sends it is refused as `invalid_request`.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, as `start_move_xy`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'monitor_ended'` or `'lid_open_before_motion'`, as `start_move_xy`.
- `PositionOutOfRangeError`: `'position_out_of_range'`, as `start_move_xy`.
- `AxisStateUnknownError`: As `start_move_xy`.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first.
- `MotorStopFailedError`: as `start_move_xy`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_move_xy`. Nothing was driven.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_xy"></a>
### `MotionAPI.start_move_xy`

```python
def start_move_xy(
    self,
    x_um: float | None = None,
    y_um: float | None = None,
    ignore_limits: bool = False,
) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); in-process arguments: `ignore_limits`; enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_move_xy`.

Start X and Y moving to a place, in um, each that is given; return the started moves.

One request: every axis given is refused before either drives, so
a refusal of one moves neither. An axis that is None is left as it
is, still, traveling or unknown, and is not read. With neither
given nothing moves and the move is done at once.

**Args**

- `x_um`: Where X goes, in um on the stage; None leaves X as it is.
- `y_um`: Where Y goes, in um on the stage; None leaves Y as it is.
- `ignore_limits`: True to drive past the configured travel, never past the motor's safety limit. In-process only: a wire request that sends it is refused as `invalid_request`.

**Returns**

One `Operation` for the axes given, done once every one is; its `result()` raises the first axis's raise, as `start_move_z`'s does for Z. Its `stop()` is `stop_motion` while a move still has its axis.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, an axis given is not a finite number. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no such axis; `'monitor_ended'`, the motion monitor has ended, so nothing would judge the move. Nothing was driven. `'lid_open_before_motion'`, the stage's lid is open: nothing was driven when it was open before the request; when it opened after X was commanded, the stage stopped X and Y was not driven.
- `PositionOutOfRangeError`: `'position_out_of_range'`, an axis given is outside its configured travel and `ignore_limits` is False. Nothing was driven.
- `AxisStateUnknownError`: An axis given does not know its position. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; `'board_lost'`, the board is no longer connected. When it is Y's, the X already driving is stopped first, by one STOP that withholds no move asked before it, and waited on until it settles.
- `MotorStopFailedError`: Y's command failed after X was driven, and the board did not take that STOP or X did not settle after it.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.move_xy_by"></a>
### `MotionAPI.move_xy_by`

```python
def move_xy_by(self, dx_um: float | None = None, dy_um: float | None = None) -> None
```

Marks: in-process; enters: `lane_call`.

Move X and Y by a distance, in um, each that is given, and return once they have arrived.

`start_move_xy_by` followed by its operation's `result()`.

**Args**

- `dx_um`: How far X moves, in um; None leaves X as it is.
- `dy_um`: How far Y moves, in um; None leaves Y as it is.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, as `start_move_xy_by`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'position_unread'`, `'monitor_ended'` or `'lid_open_before_motion'`, as `start_move_xy_by`.
- `PositionOutOfRangeError`: `'position_out_of_range'`, as `start_move_xy_by`.
- `AxisStateUnknownError`: As `start_move_xy_by`.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first.
- `MotorStopFailedError`: as `start_move_xy_by`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_move_xy_by`. Nothing was driven.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `lid_open_before_motion`, `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_xy_by"></a>
### `MotionAPI.start_move_xy_by`

```python
def start_move_xy_by(
    self,
    dx_um: float | None = None,
    dy_um: float | None = None,
) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_move_xy_by`.

Start X and Y moving by a distance, in um, each that is given; return the started moves.

As `start_move_xy`. Each distance is added to the axis's board
target, so a move still under way on it is added to, and every
target is read and refused before either axis drives.

**Args**

- `dx_um`: How far X moves, in um; None leaves X as it is.
- `dy_um`: How far Y moves, in um; None leaves Y as it is.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, a distance given is not a finite number. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no such axis; `'position_unread'`, the board did not report a target to add to; `'monitor_ended'`, as `start_move_xy`. Nothing was driven. `'lid_open_before_motion'`, as `start_move_xy`.
- `PositionOutOfRangeError`: `'position_out_of_range'`, a distance is beyond the safety limit or its target is outside the axis's travel. Nothing was driven.
- `AxisStateUnknownError`: An axis given does not know its position. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; `'board_lost'`, the board is no longer connected. When it is Y's, the X already driving is stopped first, by one STOP that withholds no move asked before it, and waited on until it settles.
- `MotorStopFailedError`: Y's command failed after X was driven, and the board did not take that STOP or X did not settle after it.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.move_z"></a>
### `MotionAPI.move_z`

```python
def move_z(
    self,
    z_um: float,
    overshoot_enabled: bool | None = None,
    ignore_limits: bool = False,
) -> None
```

Marks: in-process; enters: `lane_call`.

Move Z to a place, in um, and return once it has arrived.

`start_move_z` followed by its operation's `result()`.

**Args**

- `z_um`: Where Z goes, in um.
- `overshoot_enabled`: None for the API's approach from below; True or False forces the approach on or off, as `start_move_z` says.
- `ignore_limits`: True to drive past Z's configured travel, never past the motor's safety limit. In-process only: a wire request that sends it is refused as `invalid_request`.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, as `start_move_z`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'position_unread'` or `'monitor_ended'`, as `start_move_z`.
- `PositionOutOfRangeError`: `'position_out_of_range'`, as `start_move_z`.
- `AxisStateUnknownError`: As `start_move_z`.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_move_z`. Nothing was driven.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_z"></a>
### `MotionAPI.start_move_z`

```python
def start_move_z(
    self,
    z_um: float,
    overshoot_enabled: bool | None = None,
    ignore_limits: bool = False,
) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); in-process arguments: `ignore_limits`; enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_move_z`.

Start Z moving to a place, in um; return the started move.

A move of Z to a place approaches it from below, so the backlash
is always taken the same way. Returns once the move is started,
whichever way Z goes: a move down drives first to the backlash below
the target and then up to it, and both run after the return.

**Args**

- `z_um`: Where Z goes, in um.
- `overshoot_enabled`: Whether Z approaches the target from below, taking the backlash the same way each time; None, the default, approaches from below.
- `ignore_limits`: True to drive past Z's configured travel, never past the motor's safety limit. In-process only: a wire request that sends it is refused as `invalid_request`.

**Returns**

The move's `Operation`. It is done once Z has been set at rest, or given up, and the position listeners told: its `result()` returns None when Z arrived, and raises `MoveNotCompletedError` otherwise -- the monitor's fault (`'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'driver_failed'`, the board did not take the target after a move down's backlash leg) or `'faulted'`, each leaving Z UNKNOWN; `MoveStoppedError` `'stopped'`, a stop the board took while it moved, or `'lid_open_mid_move'`, the lid opened while it moved; `MoveStoppedError` `'superseded'`, another move or a home took Z first. The outcome is the one the move ended with, however late it is read. Its `stop()` is `stop_motion` while this move still has Z, and nothing once it has ended; the board's STOP halts every axis. A move down that has started finishes its approach from below even if another session takes control of the scope during it.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, the position is not a finite number. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no Z; `'position_unread'`, an approach from below whose start no arrival of Z's last move tells and the board did not report; `'monitor_ended'`, the motion monitor has ended, so nothing would judge the move. Nothing was driven.
- `PositionOutOfRangeError`: `'position_out_of_range'`, the target is outside Z's configured travel and `ignore_limits` is False. Nothing was driven.
- `AxisStateUnknownError`: Z does not know its position. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take the move's first target; `'board_lost'`, the board is no longer connected.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.move_z_by"></a>
### `MotionAPI.move_z_by`

```python
def move_z_by(self, dz_um: float, overshoot_enabled: bool | None = None) -> None
```

Marks: in-process; enters: `lane_call`.

Move Z by a distance, in um, and return once it has arrived.

`start_move_z_by` followed by its operation's `result()`.

**Args**

- `dz_um`: How far Z moves, in um.
- `overshoot_enabled`: Whether Z approaches the target from below, taking the backlash the same way each time; None, the default, does not.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, as `start_move_z_by`.
- `HardwareCommandRefusedError`: `'not_connected'`, `'axis_absent'`, `'position_unread'` or `'monitor_ended'`, as `start_move_z_by`.
- `PositionOutOfRangeError`: `'position_out_of_range'`, as `start_move_z_by`.
- `AxisStateUnknownError`: As `start_move_z_by`.
- `MoveFaultError`: `'driver_failed'`, the board did not take a command; or an axis did not arrive and is UNKNOWN, the motion monitor's `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`, or `'faulted'`; see `start_move_z`.
- `MoveStoppedError`: `'stopped'`, a stop ended a move; `'lid_open_mid_move'`, the lid was opened while it moved; `'superseded'`, another move or a home took an axis first.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_move_z_by`. Nothing was driven.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `exclusive_activity_running`, `axis_absent`, `activity_ended`, `not_connected`, `monitor_ended`, `scope_disconnected`
- [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `lid_open_mid_move`, `superseded`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`
- [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`MoveFaultError`](#MoveFaultError): `driver_failed`, `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`

<a id="MotionAPI.start_move_z_by"></a>
### `MotionAPI.start_move_z_by`

```python
def start_move_z_by(
    self,
    dz_um: float,
    overshoot_enabled: bool | None = None,
) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_move_z_by`.

Start Z moving by a distance, in um; return the started move.

The distance is added to Z's board target, so a move still under
way is added to. A move by a distance takes no approach from below
unless `overshoot_enabled` asks for one.

**Args**

- `dz_um`: How far Z moves, in um.
- `overshoot_enabled`: Whether Z approaches the target from below, taking the backlash the same way each time; None, the default, does not.

**Returns**

The move's `Operation`, as `start_move_z`'s.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, the distance is not a finite number. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no Z; `'position_unread'`, the board did not report the target to add to (or, approaching from below, the position); `'monitor_ended'`, as `start_move_z`. Nothing was driven.
- `PositionOutOfRangeError`: `'position_out_of_range'`, the distance is beyond the safety limit or its target is outside Z's travel. Nothing was driven.
- `AxisStateUnknownError`: Z does not know its position. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take the command; `'board_lost'`, the board is no longer connected.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.positions_to_keep"></a>
### `MotionAPI.positions_to_keep`

```python
def positions_to_keep(
    self,
    axes: Iterable[StageAxis],
    *,
    then: str,
) -> dict[StageAxis, float]
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/positions_to_keep`.

The positions of `axes`, each one an axis at rest whose reference is known.

The read for a caller that keeps a position: a sweep's center, a
reference written into a result, the Z a measurement returns to.
An axis's number is one to keep only while it is IDLE: while it
moves, the number is the motion monitor's last poll, a place the
axis was passing through; while it is UNKNOWN or HOMING, it is the
last number the axis reported before its reference was lost. The
states and the numbers come from one snapshot, so a home or a move
that starts between a separate state question and the read cannot
pass the number it left behind. X, Y and Z, in um. No serial I/O.

**Args**

- `axes`: The axes the caller keeps.
- `then`: What the caller does once the scope knows the position, ending the refusal (e.g. `'start the measurement'`).

**Returns**

dict[StageAxis, float]: Axis to its position, in the order asked.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, a name in `axes` is not 'X', 'Y' or 'Z'.
- `HardwareCommandRefusedError`: `'scope_disconnected'` after the scope's shutdown; `'not_connected'` or `'axis_absent'`, an asked axis has no motor behind it.
- `AxisMovingError`: `'axis_moving'`, naming every asked axis that is moving.
- `AxisStateUnknownError`: `'position_unknown'`, naming every asked axis that is UNKNOWN or HOMING.

**Outcomes by REST status**

- 409: [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`, `not_connected`

<a id="MotionAPI.read_interlocks"></a>
### `MotionAPI.read_interlocks`

```python
def read_interlocks(self) -> frozenset[Interlock]
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/read_interlocks`.

The stage's hardware interlocks open now (`'lid_open'`, `'stage_unpowered'`).

Empty on a board with none. Asked of the driver directly, not
queued on the IO lane: the driver reads it under its own lock,
one exchange serialized with any in flight, so the answer never
waits for a move or a home to finish, as the motion monitor's own
reads do not. It does wait for what holds that lock now: one
exchange or one poll of a home, and at most a Stop's settle (2 s).

**Returns**

frozenset[Interlock]: The open interlocks.

**Raises**

- `HardwareCommandRefusedError`: `'scope_disconnected'` after the scope's shutdown; `'not_connected'`, naming the motor controller. Nothing was asked.
- `BoardNoReplyError`: `'board_no_reply'`, the board did not answer the read; the stage's state is unknown, which is not the same answer as none open.
- `BoardPortFailedError`: `'board_port_failed'`, the port to the board failed or is not open; the state is unknown.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, the board's answer could not be read; the state is unknown.
- `BoardReportedError`: `'board_reported_error'`, the board refused the read; the state is unknown.

**Outcomes by REST status**

- 500: [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`; [`BoardReportedError`](#BoardReportedError): `board_reported_error`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `scope_disconnected`, `not_connected`

<a id="MotionAPI.remove_position_listener"></a>
### `MotionAPI.remove_position_listener`

```python
def remove_position_listener(
    self,
    listener: Callable[[StageAxis, AxisPosition], None],
) -> None
```

Marks: in-process.  
Raises nothing.

Unregister a position listener.

**Args**

- `listener`: A callable previously passed to `add_position_listener`. Silently ignores listeners that are not currently registered.

<a id="MotionAPI.remove_turret_listener"></a>
### `MotionAPI.remove_turret_listener`

```python
def remove_turret_listener(self, listener: Callable[[TurretStatus], None]) -> None
```

Marks: in-process.  
Raises nothing.

Unregister a turret listener.

**Args**

- `listener`: A callable previously passed to `add_turret_listener`. Silently ignores listeners that are not currently registered.

<a id="MotionAPI.set_precision_mode"></a>
### `MotionAPI.set_precision_mode`

```python
def set_precision_mode(self, enabled: bool) -> None
```

Marks: enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/set_precision_mode`.

Set Z's precision mode: how tightly the focus motor stops.

On, Z stops at the tight threshold and its final position is
accurate; off, it stops at the loose threshold, sooner, and its
final position drifts. Autofocus turns it off for its coarse passes
and on for its fine pass and at its end. Precision is Z's alone: the
other axes keep the threshold their controller gives them.

**Args**

- `enabled`: True for the tight threshold, False for the loose one.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no Z; nothing was sent.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`
- 500: [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="MotionAPI.start_center_on"></a>
### `MotionAPI.start_center_on`

```python
def start_center_on(self, x_fraction: float, y_fraction: float) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_center_on`.

Start X and Y moving so a point of the camera's frame comes to its center; return the started moves.

The point is `x_fraction` of the frame's width from its column 0
and `y_fraction` of its height from its row 0, in the frame as the
API returns it (`capture_still().image`): row 0 is the top of the
picture, as in the live view and a saved file. The stage moves by
`RuntimeState.frame_point_distance` for that point. Its
refusals come in the order a jog's do: the arguments, the lane's,
the motion gate's, then the objective's and the scale's. X and Y
are asked once whether they know their position and started on one
task of the IO lane, so a capture asked meanwhile never takes the
new X at the old Y.

**Args**

- `x_fraction`: How far across the frame's width, from 0 to 1.
- `y_fraction`: How far down the frame's height, from 0 at the top to 1.

**Returns**

One `Operation` for the moves started, as `start_move_xy_by`'s.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, a fraction that is not a number from 0 to 1. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no X or Y; `'not_connected'` naming the camera, no camera is connected; `'position_unread'`, `'monitor_ended'` or `'lid_open_before_motion'`, as `start_move_xy_by`. Nothing was driven.
- `AxisStateUnknownError`: An axis of the scope does not know its position. Nothing was driven.
- `ObjectiveUnknownError`: The active objective is unknown, so no distance can be measured: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'` or `'none_selected'`. Nothing was driven.
- `PixelSizeUnknownError`: `'optics_undeclared'`, `'binning_unread'` or `'frame_size_unread'`, the objective is known but no distance can be measured. Nothing was driven.
- `PositionOutOfRangeError`: `'position_out_of_range'`, a target is outside the axis's travel. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take the command; `'board_lost'`, the board is no longer connected. When it is Y's, the X already driving is stopped first, by one STOP that withholds no move asked before it, and waited on until it settles.
- `MotorStopFailedError`: Y's command failed after X was driven, and the board did not take that STOP or X did not settle after it.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`PixelSizeUnknownError`](#PixelSizeUnknownError): `binning_unread`, `frame_size_unread`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PixelSizeUnknownError`](#PixelSizeUnknownError): `optics_undeclared`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.start_jog"></a>
### `MotionAPI.start_jog`

```python
def start_jog(self, axis: StageAxis, steps: float, coarse: bool) -> Operation[None]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`.  
Route: `POST /api/v1/scope/motion/start_jog`.

Start `axis` moving by `steps` of the active objective's jog step; return the started move.

A jog is a move by a distance (`start_move_z_by`, or
`start_move_xy_by` for X or Y) of `steps` times `jog_step_um`.
Its refusals come in the order every move's do: the lane's (a run,
a home or another session's control holds the scope), then the
motion gate's, then the objective's. The step is asked only once
the scope may move: while an axis has no known position the
objective is not what stops the jog, and the gate's refusal names
what helps, a home of the scope.

**Args**

- `axis`: The axis to jog: `'X'`, `'Y'` or `'Z'`.
- `steps`: How many steps, signed: `1` or `-1` for one step up or down, a fraction or a multiple for a gesture that scales it.
- `coarse`: True for the coarse step, False for the fine one.

**Returns**

The move's `Operation`, as `start_move_z_by`'s.

**Raises**

- `ArgumentRefusedError`: `'not_offered'`, `axis` is not 'X', 'Y' or 'Z'; `'not_a_number'`, `steps` is not a finite number. Nothing was driven.
- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'`, no motor controller or no such axis; `'position_unread'`, the board did not report a target to add to; `'monitor_ended'`, as `start_move_z_by`; `'lid_open_before_motion'`, as `start_move_xy_by`. Nothing was driven.
- `AxisStateUnknownError`: An axis of the scope does not know its position, whichever axis is jogged. Nothing was driven.
- `ObjectiveUnknownError`: The scope may move but its active objective is unknown, so no step can be sized: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'`, or `'none_selected'` (no turret, no objective confirmed). Nothing was driven.
- `PositionOutOfRangeError`: `'position_out_of_range'`, the jog is beyond the safety limit or its target is outside the axis's travel. Nothing was driven.
- `MoveFaultError`: `'driver_failed'`, the board did not take the command; `'board_lost'`, the board is no longer connected.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `position_unread`, `lid_open_before_motion`, `exclusive_activity_running`; [`AxisStateUnknownError`](#AxisStateUnknownError): `position_unknown`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`, `activity_ended`; [`PositionOutOfRangeError`](#PositionOutOfRangeError): `position_out_of_range`
- 500: [`MoveFaultError`](#MoveFaultError): `driver_failed`, `board_lost`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `monitor_ended`, `scope_disconnected`

<a id="MotionAPI.stop_motion"></a>
### `MotionAPI.stop_motion`

```python
def stop_motion(self) -> None
```

Route: `POST /api/v1/scope/motion/stop_motion`.

Stop all in-flight motor moves.

Idempotent. Each axis stops where it is. The stop does not wait
behind queued moves, so it reaches the board while a move drives.

A home is stopped only on a board that can take a STOP while it
homes (the LS720's); on any other, a Stop while the home drives is
refused and the home runs to its end.

A press -- taken, failed or refused -- withholds every move asked
before it that has not yet driven, from any client and any queue.
It ends the live run and a manual recording, even when the STOP
itself is refused or fails: its press listeners are told first.

**Raises**

- `HardwareCommandRefusedError`: `'not_connected'` or `'axis_absent'` with no motor controller; `'home_not_stoppable'` while a home drives on a board that cannot stop one. Nothing was sent.
- `MotorStopFailedError`: the board did not take the STOP, so the stage may still be moving. Chained from the driver's error. The moves asked before it are withheld regardless.

**Outcomes by REST status**

- 409: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `home_not_stoppable`
- 422: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `axis_absent`
- 500: [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="MotionAPI.target_positions"></a>
### `MotionAPI.target_positions`

```python
target_positions: dict[StageAxis, float | None]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/target_positions`.  
Raises nothing.

The target of every stage axis the scope has a position for (where it is commanded to go), by axis name, in um.

The last target this API wrote to the board for each axis, while
the move runs and after it arrives: the commanded number, not the
polled position, which sits up to a microstep off it. While a Z
move's backlash leg runs, it is the move's final target, the one it
approaches from below once the leg arrives. A relative
move's target is the board's own target plus the offset, so it
carries that target's microstep rounding. Where no target was
reached it is the polled position: before the axis's first move,
after a home, and after a STOP ended the move, its leg included. A
refused move writes nothing, so the previous target stands.

An axis whose position is not known -- UNKNOWN or HOMING, or every
axis while the motor board is lost, as `axis_positions` answers
it -- answers None: no move stands and none may start, so it has
no target. The states, the moves and the numbers come from one
snapshot.

An axis with no hardware behind it is left out, and so is the
turret, which has a slot (`turret_status`). No serial I/O.

<a id="MotionAPI.turret_status"></a>
### `MotionAPI.turret_status`

```python
turret_status: TurretStatus | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/motion/turret_status`.  
Raises nothing.

The turret's state and the slot in the light path, read together; None on a scope with no turret.

The slot is the one the last turret command (`move_turret`, a
home) left the turret in, recorded only when that command returned
without error and no stop was issued while it ran. It is None before
the first such command, while one is in flight, after one failed,
and whenever the turret's position is lost. The turret has no
encoder, so nothing else can say which slot is in the light path;
the controller's step count is not a slot. The state is the
turret's `AxisState`, which says what the slot alone cannot:
whether it is homing, moving, or lost.

A scope has a turret as `capabilities.has_turret` answers. With
the motor board lost, or never come up, the turret is UNKNOWN with
no slot. No serial I/O.

<a id="MotionAPI.wait_until_finished_moving"></a>
### `MotionAPI.wait_until_finished_moving`

```python
def wait_until_finished_moving(self, timeout_s: float = 120.0) -> None
```

Marks: in-process.

Block until every axis moving now has stopped; raise if one did not stop well.

For motion the caller did not start, or started without keeping its
operation. A move the caller started is judged by its operation's
`result()`, which also knows when a stop or a later move ended it;
this wait judges only whether each axis stopped with a known
position. An axis a stop halted is IDLE where it stopped, so after a
stop this returns.

The axes it waits for are those MOVING or HOMING when it is called.
An axis that was not moving is not this wait's business -- one that
was never homed among them -- so a scope with unhomed X and Y can
still wait on its Z. Waits on the per-axis arrival events the motion
monitor sets; no serial I/O from the calling thread.

**Args**

- `timeout_s`: Maximum seconds to wait for all of them (default 120s).

**Raises**

- `MoveFaultError`: An axis it waited for ended UNKNOWN (the monitor's own object when it gave the axis up: `'stalled'`, `'board_lost'`, `'position_unread_after_move'`, `'status_unread'` or `'monitor_ended_mid_move'`; else `'faulted'`).
- `MoveStoppedError`: An axis it waited for ended UNKNOWN after a STOP ended its move, as the close's does: `'stopped'`, or `'superseded'`.
- `MoveWaitExpiredError`: `'still_moving'`, a `TimeoutError`: an axis was still moving when `timeout_s` ran out; its state is left to its own move.
- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout_s` is not a wait from 0 to 30 days: a NaN deadline would end the wait at once, and one longer than the host can hold would raise out of it.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, which a wait of up to `timeout_s` would freeze.

**Outcomes**

- [`MoveStoppedError`](#MoveStoppedError): `stopped`, `superseded`
- [`MoveWaitExpiredError`](#MoveWaitExpiredError): `still_moving`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`
- [`MoveFaultError`](#MoveFaultError): `stalled`, `board_lost`, `position_unread_after_move`, `status_unread`, `monitor_ended_mid_move`, `faulted`

<a id="RuntimeState"></a>
## `lumascope.RuntimeState`

Reached through `session.scope.runtime_state`; on the wire, `/api/v1/scope/runtime_state/`.  
Held in: [`Lumascope.runtime_state`](#Lumascope.runtime_state).

The answers for the user configuration a Lumascope acts on
(labware / objective / turret / stage), read from the session's settings.

| Member | Summary |
|---|---|
| [`frame_point_distance`](#RuntimeState.frame_point_distance) | The stage distance from the center of the camera's frame to a point of it. |
| [`frame_point_plate`](#RuntimeState.frame_point_plate) | The plate position of a point of the camera's frame, or why it is unknown. |
| [`optics_status`](#RuntimeState.optics_status) | The objective in the light path and the frame's extent on the sample, each its value or why it is unknown. |
| [`pixel_size_um`](#RuntimeState.pixel_size_um) | The effective pixel size: micrometers per pixel at the current objective and the camera's binning, the scale a saved image carries. |
| [`plate_to_stage`](#RuntimeState.plate_to_stage) | Convert a plate position (mm) to a stage position (um), as `stage_to_plate` inverted. |
| [`stage_offset`](#RuntimeState.stage_offset) | The stage offset for coordinate transformations, from the settings. |
| [`stage_to_plate`](#RuntimeState.stage_to_plate) | Convert a stage position (um) to a plate position (mm). |

<a id="RuntimeState.frame_point_distance"></a>
### `RuntimeState.frame_point_distance`

```python
def frame_point_distance(self, x_fraction: float, y_fraction: float) -> StageDistance
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/runtime_state/frame_point_distance`.

The stage distance from the center of the camera's frame to a point of it.

The point is `x_fraction` of the frame's width from its column 0
and `y_fraction` of its height from its row 0, in the frame as the
API returns it (`capture_still().image`): row 0 is the top of the
picture, as in the live view and a saved file. A fraction is the same
place on the sample at every binning and frame size. The distance is
at the current objective and binning; moving the stage by it brings
the point to the center (`MotionAPI.start_center_on`).

**Args**

- `x_fraction`: How far across the frame's width, from 0 to 1.
- `y_fraction`: How far down the frame's height, from 0 at the top to 1.

**Returns**

StageDistance: Positive `dx_um` for a point right of center, positive `dy_um` for one above it; (0.5, 0.5) is the center.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, a fraction that is not a number from 0 to 1.
- `ObjectiveUnknownError`: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'` or `'none_selected'`, as `OpticsStatus.field_of_view` holds them.
- `HardwareCommandRefusedError`: `'not_connected'` or `'scope_disconnected'`, as `OpticsStatus.field_of_view` holds them.
- `PixelSizeUnknownError`: `'optics_undeclared'`, `'binning_unread'` or `'frame_size_unread'`, as `OpticsStatus.field_of_view` holds them.
- `ConfigurationDefectError`: `'scope_not_composed'`, no session has bound this scope.

**Outcomes by REST status**

- 409: [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`PixelSizeUnknownError`](#PixelSizeUnknownError): `binning_unread`, `frame_size_unread`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`; [`PixelSizeUnknownError`](#PixelSizeUnknownError): `optics_undeclared`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="RuntimeState.frame_point_plate"></a>
### `RuntimeState.frame_point_plate`

```python
def frame_point_plate(
    self,
    x_fraction: float,
    y_fraction: float,
) -> coord_transformations.PlateLocation | HardwareCommandRefusedError | AxisStateUnknownError | ObjectiveUnknownError | PixelSizeUnknownError
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/runtime_state/frame_point_plate`.

The plate position of a point of the camera's frame, or why it is unknown.

Where the point is on the selected plate now: the stage's X and Y
plus the point's distance from the frame's center
(`frame_point_distance`), as `stage_to_plate` states it. The read
for a display, such as the plate position under a cursor: an
unknown is answered as the refusal that says why, never raised.
Judged on X and Y alone; Z's position does not move the point.
It answers mid-move, where the frame is that instant.

**Args**

- `x_fraction`: How far across the frame's width, from 0 to 1.
- `y_fraction`: How far down the frame's height, from 0 at the top to 1.

**Returns**

The `PlateLocation`, in mm, `z_um` None; or the first reason it is unknown, in this order: `HardwareCommandRefusedError`, `'scope_disconnected'`, `'not_connected'` or `'axis_absent'`, the scope has no motor controller or no X or Y; `AxisStateUnknownError`, X or Y does not know its position, homing or lost; then the field of view's refusal (`optics_status`).

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, a fraction that is not a number from 0 to 1.
- `CatalogNameRefusedError`: `'labware_unknown'`, the selected labware is not in the catalog.
- `ConfigurationDefectError`: `'scope_not_composed'`, no session has bound this scope.

**Outcomes by REST status**

- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `out_of_range`; [`CatalogNameRefusedError`](#CatalogNameRefusedError): `labware_unknown`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`

<a id="RuntimeState.optics_status"></a>
### `RuntimeState.optics_status`

```python
optics_status: OpticsStatus  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/runtime_state/optics_status`.

The objective in the light path and the frame's extent on the sample, each its value or why it is unknown.

The read for a display: it answers an unknown as the refusal that
says why. Both fields come from one reading of the
objective. No serial I/O: the turret slot and the camera's binning
and frame are the ones last reported.

**Returns**

OpticsStatus: Each value, or its refusal.

**Raises**

- `ConfigurationDefectError`: `'scope_not_composed'`, no session has bound this scope.

**Outcomes by REST status**

- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`

<a id="RuntimeState.pixel_size_um"></a>
### `RuntimeState.pixel_size_um`

```python
pixel_size_um: float  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/runtime_state/pixel_size_um`.

The effective pixel size: micrometers per pixel at the current
objective and the camera's binning, the scale a saved image carries.

A display reads it as a state through `optics_status`.

**Raises**

- `ObjectiveUnknownError`: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'` or `'none_selected'`, no objective is known, as `ScopeSession.objective_id`.
- `HardwareCommandRefusedError`: `'not_connected'`, no camera is connected; `'scope_disconnected'`, after the scope's shutdown.
- `PixelSizeUnknownError`: `'optics_undeclared'`, the scope cannot report its optics; `'binning_unread'`, the camera has not reported its binning.
- `ConfigurationDefectError`: `'scope_not_composed'`, no session has bound this scope.

**Outcomes by REST status**

- 409: [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`PixelSizeUnknownError`](#PixelSizeUnknownError): `binning_unread`
- 422: [`PixelSizeUnknownError`](#PixelSizeUnknownError): `optics_undeclared`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`

<a id="RuntimeState.plate_to_stage"></a>
### `RuntimeState.plate_to_stage`

```python
def plate_to_stage(
    self,
    x_mm: float,
    y_mm: float,
    *,
    labware_id: str | None = None,
    stage_offset: coord_transformations.StageOffset | None = None,
) -> coord_transformations.StagePosition
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/runtime_state/plate_to_stage`.

Convert a plate position (mm) to a stage position (um), as `stage_to_plate` inverted.

Not bounded: a position off the stage's travel converts, and the
move to it is refused.

**Args**

- `x_mm`: The plate X, in mm.
- `y_mm`: The plate Y, in mm.
- `labware_id`: The plate the position is stated on; None for the selected plate. A protocol's positions are on the plate it stores.
- `stage_offset`: Where the plate is mounted on the stage, in um; None for the live offset. A run keeps the offset it started with.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, a coordinate or an offset axis is not a finite number.
- `CatalogNameRefusedError`: `'labware_unknown'`, `labware_id` is not a plate the catalog has.
- `ConfigurationDefectError`: `'scope_not_composed'`, no session has bound this scope, and `labware_id` or `stage_offset` was left to the settings.

**Outcomes by REST status**

- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `labware_unknown`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`

<a id="RuntimeState.stage_offset"></a>
### `RuntimeState.stage_offset`

```python
stage_offset: coord_transformations.StageOffset  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/runtime_state/stage_offset`.

The stage offset for coordinate transformations, from the settings.

The stored setting `stage_offset`, as a `StageOffset`.

**Returns**

Where the plate is mounted on the stage, in um.

**Raises**

- `ConfigurationDefectError`: `'scope_not_composed'`, no session has bound this scope.

**Outcomes by REST status**

- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`

<a id="RuntimeState.stage_to_plate"></a>
### `RuntimeState.stage_to_plate`

```python
def stage_to_plate(
    self,
    x_um: float,
    y_um: float,
    *,
    labware_id: str | None = None,
    stage_offset: coord_transformations.StageOffset | None = None,
) -> coord_transformations.PlateLocation
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/runtime_state/stage_to_plate`.

Convert a stage position (um) to a plate position (mm).

`plate_to_stage` inverts it. Answered with `z_um` None, so the
answer is a `PlateLocation` that `MotionAPI.move_to_plate` takes
as it is, moving X and Y and leaving Z where it is.

**Args**

- `x_um`: The stage X, in um.
- `y_um`: The stage Y, in um.
- `labware_id`: The plate the position is stated on; None for the selected plate. A protocol's positions are on the plate it stores.
- `stage_offset`: Where the plate is mounted on the stage, in um; None for the live offset. A run keeps the offset it started with.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, a coordinate or an offset axis is not a finite number.
- `CatalogNameRefusedError`: `'labware_unknown'`, `labware_id` is not a plate the catalog has.
- `ConfigurationDefectError`: `'scope_not_composed'`, no session has bound this scope, and `labware_id` or `stage_offset` was left to the settings.

**Outcomes by REST status**

- 422: [`CatalogNameRefusedError`](#CatalogNameRefusedError): `labware_unknown`
- 500: [`ConfigurationDefectError`](#ConfigurationDefectError): `scope_not_composed`

<a id="SimulationAPI"></a>
## `lumascope.SimulationAPI`

Reached through `session.scope.simulation`; on the wire, `/api/v1/scope/simulation/`.  
Returned by: [`Lumascope.simulation`](#Lumascope.simulation).

Fault injection on a simulated scope; every member refuses on a real one.

Holds the simulated boards the scope built, which are the drivers
themselves on the fast tier, the boards behind the production drivers
on the firmware tiers, and the devices behind them on a Classic model.

The simulator's own surface, outside what 4.0 freezes: its members may
change in any 4.x release, and it carries no version of its own, since
it ships with the release.

| Member | Summary |
|---|---|
| [`answer_model`](#SimulationAPI.answer_model) | The motor board names `model` as its own, until `clear`. |
| [`bind_camera_usb_driver`](#SimulationAPI.bind_camera_usb_driver) | Windows binds a USB identity of the simulated FX2 to `service`, with `problem_code`. |
| [`clear`](#SimulationAPI.clear) | Every injected fault taken back, newest first: drops, holds, refused writes and stalls lifted, boards plugged back in and answering, faults out of the hardware. A board that found its cable pulled is plugged in but stays disconnected for the rest of the session, as a real one does: nothing reconnects a part during a session. A removed camera, an FX2 unplugged or silenced, and a reboot under way are not undone, as on a real scope. |
| [`delay_delivery`](#SimulationAPI.delay_delivery) | The camera's frames are stored `frames` behind their hand-over from now on, as through a driver queue that has fallen behind. |
| [`delay_reply`](#SimulationAPI.delay_reply) | The board's next reply comes `delay_s` seconds late. |
| [`drop_replies`](#SimulationAPI.drop_replies) | The board answers nothing to its next `count` commands. |
| [`exposed_under`](#SimulationAPI.exposed_under) | What a frame the simulated camera delivered was exposed under: the settings its sensor applied when its exposure started, and Z when it ended. |
| [`fail_home`](#SimulationAPI.fail_home) | `axis`'s home fails in the simulated hardware, until `clear`. |
| [`hold_axis`](#SimulationAPI.hold_axis) | `axis`'s next move halts part of the way and never arrives, until `clear`. |
| [`injected`](#SimulationAPI.injected) | The faults injected since the last `clear`, oldest first, as asked. |
| [`interlock`](#SimulationAPI.interlock) | The stage's interlock inputs read as given, until `clear`. |
| [`light_outside`](#SimulationAPI.light_outside) | The sample is lit from outside the scope from now on, and the scope records no change. |
| [`reboot`](#SimulationAPI.reboot) | The board's firmware restarts and forgets everything it knew. |
| [`refuse_camera_read`](#SimulationAPI.refuse_camera_read) | The camera's next `count` reads of `node` fail as the real driver that reads the node fails (`SimulatedCamera.FAILED_READS`): each raises `CameraReadFailedError`. |
| [`refuse_camera_write`](#SimulationAPI.refuse_camera_write) | The camera's next `count` writes of `node` answer `answer`. |
| [`refuse_led_write`](#SimulationAPI.refuse_led_write) | The LED board refuses its next `count` writes and stays on the bus. |
| [`refuse_stream_start`](#SimulationAPI.refuse_stream_start) | The camera refuses its next `count` stream starts and stays on the bus. |
| [`remove_camera`](#SimulationAPI.remove_camera) | The camera leaves the bus, as a real one does when removed. |
| [`replug`](#SimulationAPI.replug) | The board's cable goes back in. |
| [`silence`](#SimulationAPI.silence) | The board answers no command from now on, until `unsilence`. |
| [`slow_next_stop`](#SimulationAPI.slow_next_stop) | The camera's next stream stop takes `stop_s` to return, as a stalled 1.1.0 daA3840's does. |
| [`stall_stream`](#SimulationAPI.stall_stream) | The camera's stream delivers no frame for a while, staying connected and grabbing. |
| [`unplug`](#SimulationAPI.unplug) | The board's cable is pulled: its port fails from the next command. |
| [`unsilence`](#SimulationAPI.unsilence) | The board answers again after `silence`. |
| [`withhold_chunk`](#SimulationAPI.withhold_chunk) | The camera's next `frames` frames arrive without their `chunk`. |

<a id="SimulationAPI.answer_model"></a>
### `SimulationAPI.answer_model`

```python
def answer_model(self, model: str | None) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/answer_model`.

The motor board names `model` as its own, until `clear`.

Its axes stay the ones it was built with, as a board whose firmware
names a model its motors are not: `diagnostics.motor_info`
reports the answer, and bring-up reads it to decide the scope's
model.

**Args**

- `model`: The model name the board's info answers with; None names none.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'fault_unknown'` for a scope with no motor board; `'not_injectable_on_board'` on every board but the fast motor board: the firmware boards and the TMCM-6110 answer with the model they were built as.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.bind_camera_usb_driver"></a>
### `SimulationAPI.bind_camera_usb_driver`

```python
def bind_camera_usb_driver(
    self,
    hardware_id: str,
    service: str | None,
    *,
    problem_code: int | None,
) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/bind_camera_usb_driver`.

Windows binds a USB identity of the simulated FX2 to `service`, with `problem_code`.

The simulated FX2 comes up on WinUSB, as Windows binds it with
LumaViewPro's package installed, and WinUSB stands for that package;
any other driver stands for another package, as LumaView's libusbK
package binds both identities. The camera already up
keeps running: the binding is read by the support report and by
the camera driver's repair (`ScopeSession.apply_remedy`), and
checked at the next connect.

**Args**

- `hardware_id`: `USB\VID_04B4&PID_8613` (the bootloader) or `USB\VID_04B4&PID_EA17` (the running firmware).
- `service`: The driver's service, as Windows names it (`'libusbK'`); None for no driver.
- `problem_code`: Device Manager's problem code on the device, as Windows gives it: 28 on no driver, 31 for a driver it could not load; None for a driver it started.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'fault_unknown'` for any other hardware ID; `'not_injectable_on_board'` on any camera but the FX2.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.clear"></a>
### `SimulationAPI.clear`

```python
def clear(self) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/clear`.

Every injected fault taken back, newest first: drops, holds,
refused writes and stalls lifted, boards plugged back in and
answering, faults out of the hardware. A board that found its cable
pulled is plugged in but stays disconnected for the rest of the
session, as a real one does: nothing reconnects a part during a
session. A removed camera, an FX2 unplugged or silenced, and a
reboot under way are not undone, as on a real scope.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.delay_delivery"></a>
### `SimulationAPI.delay_delivery`

```python
def delay_delivery(self, frames: int) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/delay_delivery`.

The camera's frames are stored `frames` behind their hand-over
from now on, as through a driver queue that has fallen behind.

Each frame is numbered and timed when the driver has it, and stored
once `frames` more have been handed over after it, so a frame
handed over before a change can be stored well after it and is still
placed before it. The backlog builds over the next `frames`
frames, in which none is stored; the first frame stored after this
call says it stands. `clear` takes it back and the held frames
are stored at once.

**Args**

- `frames`: How many frames behind its hand-over each frame is stored, 1 or more.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_a_number'` or `'fault_bound'` for fewer than 1 frame; `'not_injectable_on_board'` on the FX2, whose frames come over its own link.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.delay_reply"></a>
### `SimulationAPI.delay_reply`

```python
def delay_reply(self, board: Board, delay_s: float) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/delay_reply`.

The board's next reply comes `delay_s` seconds late.

A reply later than the driver waits for is no reply to it: the
board did what it was told, and the host was not told so.

**Args**

- `board`: `MOTOR` or `LED`, a board this scope has.
- `delay_s`: How late the reply comes, in seconds, above 0.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'`, `board` is not a `Board`; `'fault_unknown'` for a board this scope lacks; `'not_a_number'` or `'fault_bound'` for a delay not above 0 or past 30 days, the longest wait every host can hold; `'not_injectable_on_board'` on every board but a firmware board, the only one with a link to delay.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_unknown`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.drop_replies"></a>
### `SimulationAPI.drop_replies`

```python
def drop_replies(
    self,
    board: Board,
    count: int | None = 1,
    command: str | None = None,
) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/drop_replies`.

The board answers nothing to its next `count` commands.

**Args**

- `board`: `MOTOR` or `LED`, a board this scope has.
- `count`: How many replies go missing, 1 or more; None for every one until `clear`, as a register the board stops reporting is missing from every poll. Taken by the fast motor board only: a firmware board's link drops a counted few.
- `command`: Only commands with this first word, such as `'ACTUAL_RZ'` or `'STOP'`; any command when None. Taken by the fast motor board only: a firmware board's link loses whichever reply comes next.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'`, `board` is not a `Board`; `'fault_unknown'` for a board this scope lacks; `'fault_bound'` for a count below 1; `'argument_not_on_board'` for a count of None on a firmware board; `'not_injectable_on_board'` on the fast LED board, which has no link to drop a reply on, and on a Classic model's boards, which have `silence`; `'argument_not_on_board'` for a command on a firmware board.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_unknown`, `fault_bound`, `argument_not_on_board`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.exposed_under"></a>
### `SimulationAPI.exposed_under`

```python
def exposed_under(self, frame: Frame) -> SensorExposure
```

Marks: in-process; reads (changes nothing).

What a frame the simulated camera delivered was exposed under:
the settings its sensor applied when its exposure started, and Z
when it ended.

A frame's chunks name the register when it was tagged, which a
change reaches before the frames already started show it; this is
what the pixels show, so a test can judge a frame by what it was
made under, never by its pixels or by the gate's own answer.

**Args**

- `frame`: A frame the simulated camera delivered, among the most recent it keeps records of.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_injectable_on_board'` on the FX2, which keeps no record; `'exposure_not_recorded'` for a frame this camera did not deliver, or one older than the records it keeps (`SimulatedCamera.EXPOSURE_RECORDS_KEPT`).

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_injectable_on_board`, `exposure_not_recorded`

<a id="SimulationAPI.fail_home"></a>
### `SimulationAPI.fail_home`

```python
def fail_home(self, axis: Axis, how: HomeFault) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/fail_home`.

`axis`'s home fails in the simulated hardware, until `clear`.

**Args**

- `axis`: The axis whose home fails.
- `how`: `'switch_never_trips'` (its home switch never closes), `'stall'` (the motor stalls) or `'absent'` (no motor).

**Raises**

- `ArgumentRefusedError`: `'not_offered'` for `axis` or `how`; `'needs_simulated_scope'`; `'fault_unknown'` for a scope with no motor board; `'not_injectable_on_board'` on the fast motor board, which runs no firmware to fail a home; `'argument_not_on_board'` for a `how` the TMCM-6110 cannot show (it has `how='switch_never_trips'`).

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`, `needs_simulated_scope`, `fault_unknown`, `not_injectable_on_board`, `argument_not_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.hold_axis"></a>
### `SimulationAPI.hold_axis`

```python
def hold_axis(self, axis: Axis, at_fraction: float = 0.5) -> Operation[None]
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/hold_axis`.

`axis`'s next move halts part of the way and never arrives, until `clear`.

A stop, a home or a new target on the axis ends the move it holds,
and with it the hold, as on a real stage.

**Args**

- `axis`: The axis whose next move is held.
- `at_fraction`: How far along its travel it halts, above 0 and below 1.

**Returns**

An operation done once the move has halted at the hold, for a caller acting on a move while it travels: waited on, it replaces a guess with a clock at how far the move has got; over REST it is a job. Its `result()` raises `HoldEndedError` when the hold ended before the move reached it. It has no stop: `clear` releases the move, which then travels the rest.

**Raises**

- `ArgumentRefusedError`: `'not_offered'` for `axis`; `'needs_simulated_scope'`; `'not_a_number'` or `'fault_bound'` for a fraction outside 0 to 1; `'fault_unknown'` for a scope with no motor board; `'not_injectable_on_board'` on every board but the fast motor board: the firmware's axis reaches its target whatever is injected, and the TMCM-6110's arrives too.
- `HoldEndedError`: `'stopped'`, `'superseded'`, `'homed'` or `'released'`, the hold ended before the move reached it; the operation raises it, never the call.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`HoldEndedError`](#HoldEndedError): `stopped`, `superseded`, `homed`, `released`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`, `needs_simulated_scope`, `fault_bound`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.injected"></a>
### `SimulationAPI.injected`

```python
injected: tuple[InjectedFault, ...]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/scope/simulation/injected`.

The faults injected since the last `clear`, oldest first, as asked.

A one-shot fault stays listed after it has taken its command.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`.

**Outcomes by REST status**

- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`

<a id="SimulationAPI.interlock"></a>
### `SimulationAPI.interlock`

```python
def interlock(self, lid_open: bool | None = None, powered: bool | None = None) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/interlock`.

The stage's interlock inputs read as given, until `clear`.

`clear` reads the lid closed and the stage powered again.

**Args**

- `lid_open`: Whether the lid input reads open; None leaves it as it is.
- `powered`: Whether the stage's power input reads powered; None leaves it as it is.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'fault_unknown'` for a scope with no motor board; `'not_injectable_on_board'` on every board but the TMCM-6110, the only one with interlock inputs.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.light_outside"></a>
### `SimulationAPI.light_outside`

```python
def light_outside(self, illumination_ma: float) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/light_outside`.

The sample is lit from outside the scope from now on, and the
scope records no change.

As an illuminator LVP does not drive, such as another program's
shutter: exposures starting from now are lit by it as well as by
the LEDs, as the simulated camera's reference LED lit at
`illumination_ma` would light them, while the LED state and frame
validity record nothing. `exposed_under` names it in each frame's
`outside_light_ma`. `clear` puts it out.

**Args**

- `illumination_ma`: The light, as the reference LED's current that makes it, more than 0 mA.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'fault_unknown'` on a scope whose camera did not come up; `'not_a_number'` or `'fault_bound'` for 0 mA or less; `'not_injectable_on_board'` on the FX2, whose sample is lit by its own LED board alone.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_unknown`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.reboot"></a>
### `SimulationAPI.reboot`

```python
def reboot(self, board: Board, booting_for_s: float = 0.0) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/reboot`.

The board's firmware restarts and forgets everything it knew.

Its port fails at once, as USB re-enumerates, and the board is found
again once it has booted.

**Args**

- `board`: `MOTOR` or `LED`, a board this scope has.
- `booting_for_s`: How long the board takes to boot before it is found again, in seconds, from 0 to 30 days.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'`, `board` is not a `Board`; `'fault_unknown'`; `'not_a_number'` or `'fault_bound'` for a negative boot or one past 30 days; `'not_injectable_on_board'` on every board but a firmware board, the only one with firmware to restart.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_unknown`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.refuse_camera_read"></a>
### `SimulationAPI.refuse_camera_read`

```python
def refuse_camera_read(
    self,
    node: CameraReadNode,
    answer: CameraReadAnswer,
    count: int = 1,
) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/refuse_camera_read`.

The camera's next `count` reads of `node` fail as the real
driver that reads the node fails (`SimulatedCamera.FAILED_READS`):
each raises `CameraReadFailedError`.

The minimum exposure's is the range read the camera API makes after
each readout change (`camera.setting_limits`), offered so a failed
range read is proven without a body. A real driver fails the pixel-format read only before its
first good read after a connect, since it keeps the format it read.

**Args**

- `node`: The setting read: `'gain'`, `'exposure'`, `'frame_size'` (the window the camera acquires), `'frame_grid'` (the windows it can acquire, which a frame size write reads first), `'binning'`, `'pixel_format'`, `'pixel_formats'` (the formats offered, which a pixel format write reads first), `'black_level'`, `'black_level_range'` (the range `set_black_level` accepts), `'frame_rate'`, `'minimum_exposure'` (the exposure floor, read into `camera.setting_limits`), `'auto_gain'`, `'auto_exposure'` or `'grabbing'` (whether the camera is acquiring, which every write's config guard reads first).
- `answer`: `'failed'`, the read raises; or `'removed'`, the same raise with the camera gone from the bus during the read (it stays removed for the session, as after `remove_camera`).
- `count`: How many reads in a row meet it, 1 or more.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'` for a node or an answer; `'fault_bound'` for a count below 1; `'not_injectable_on_board'` on the FX2 camera.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.refuse_camera_write"></a>
### `SimulationAPI.refuse_camera_write`

```python
def refuse_camera_write(
    self,
    node: CameraWriteNode,
    answer: CameraWriteAnswer,
    count: int = 1,
) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/refuse_camera_write`.

The camera's next `count` writes of `node` answer `answer`.

**Args**

- `node`: The setting written: `'gain'`, `'exposure'`, `'auto_exposure'`, `'frame_size'`, `'binning'`, `'pixel_format'`, `'black_level'`, `'auto_gain'`, or `'auto_gain_once'`.
- `answer`: What the node write answers: `'raise'` (`CameraWriteFailedError`, the driver's failed node write); `'removed'` (the same, with the camera gone from the bus during the write; it stays removed for the session, as after `remove_camera`); `'no_answer'` (`CameraNoAnswerError`: the write timed out, and the camera stays on the bus). Each moves nothing. Or `'unreported'`: the write is made and answers nothing, as a driver's whose read-back failed after the write took (not for `'frame_size'`, whose write answers the window it delivers).
- `count`: How many writes in a row meet it, 1 or more: the API sends a write the camera did not answer once more, so a second unanswered write takes 2.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'` for a node, or an answer that node's write does not give, offering those it gives; `'fault_bound'` for a count below 1; `'not_injectable_on_board'` on the FX2 camera.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.refuse_led_write"></a>
### `SimulationAPI.refuse_led_write`

```python
def refuse_led_write(self, count: int = 1) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/refuse_led_write`.

The LED board refuses its next `count` writes and stays on the bus.

An LED command whose write is refused raises the LED board's
`BoardPortFailedError` to its caller, and the LED stays connected
for the next command.

**Args**

- `count`: How many writes in a row are refused, 1 or more; on the FX2 each LED command is three writes.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'fault_unknown'` on a scope with no LED board; `'not_a_number'` or `'fault_bound'` for fewer than 1 write; `'not_injectable_on_board'` on any LED board but the FX2.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_unknown`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.refuse_stream_start"></a>
### `SimulationAPI.refuse_stream_start`

```python
def refuse_stream_start(self, count: int = 1) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/refuse_stream_start`.

The camera refuses its next `count` stream starts and stays on the bus.

A start the camera refuses raises `CameraStreamStartFailedError` to
whoever started the stream, and the camera is left connected and not
streaming; the restart after a configuration write that is refused
is told once by the stream check, the write itself unrefused.

**Args**

- `count`: How many stream starts in a row are refused, 1 or more.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_a_number'` or `'fault_bound'` for fewer than 1 start.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_bound`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.remove_camera"></a>
### `SimulationAPI.remove_camera`

```python
def remove_camera(self) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/remove_camera`.

The camera leaves the bus, as a real one does when removed.

It stays removed for the session: `clear` does not bring it back,
as nothing brings back a removed real camera but a new session.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'fault_unknown'` on a scope whose camera did not come up.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_unknown`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.replug"></a>
### `SimulationAPI.replug`

```python
def replug(self, board: Board) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/replug`.

The board's cable goes back in.

A board that found its cable pulled stays disconnected for the rest
of the session, as a real one does: nothing reconnects a part during
a session. A running scope's board finds it at once: a move after an
`unplug` is `'board_lost'` with or without a `replug` between,
and every command after that `'not_connected'`.

**Args**

- `board`: `MOTOR` or `LED`, a board this scope has.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'`, `board` is not a `Board`; `'fault_unknown'`; `'not_injectable_on_board'` where `unplug` is, and on the FX2, which re-enumerates on its own.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.silence"></a>
### `SimulationAPI.silence`

```python
def silence(self, board: Board) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/silence`.

The board answers no command from now on, until `unsilence`.

**Args**

- `board`: `MOTOR` or `LED`, a board this scope has.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'`, `board` is not a `Board`; `'fault_unknown'`; `'not_injectable_on_board'` on the fast LED board and a firmware board, whose silence is `unplug`.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.slow_next_stop"></a>
### `SimulationAPI.slow_next_stop`

```python
def slow_next_stop(self, stop_s: float) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/slow_next_stop`.

The camera's next stream stop takes `stop_s` to return, as a stalled 1.1.0 daA3840's does.

The stop is a caller's, or a frame-size, binning or pixel-format
change's; whatever asked for it waits it out, and the camera then
stops and is restarted as it would be. `clear` takes back a slow
stop that no stop has met yet.

**Args**

- `stop_s`: How long the stop takes, above 0 s, at most 30 days.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_a_number'` or `'fault_bound'` for a time outside its range; `'not_injectable_on_board'` on the FX2, whose stops are not timed.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.stall_stream"></a>
### `SimulationAPI.stall_stream`

```python
def stall_stream(self, after_s: float, for_s: float) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/stall_stream`.

The camera's stream delivers no frame for a while, staying connected and grabbing.

**Args**

- `after_s`: How long from now the stall starts, in seconds, 0 or more.
- `for_s`: How long the stall lasts, in seconds, more than 0.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_a_number'` or `'fault_bound'` for a negative start or a stall of no length; `'not_injectable_on_board'` on the FX2, whose stream does not resume (`silence('led')` stops it).

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.unplug"></a>
### `SimulationAPI.unplug`

```python
def unplug(self, board: Board) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/unplug`.

The board's cable is pulled: its port fails from the next command.

**Args**

- `board`: `MOTOR` or `LED`, a board this scope has.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'`, `board` is not a `Board`; `'fault_unknown'`; `'not_injectable_on_board'` on the fast LED board, which has no link to lose.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.unsilence"></a>
### `SimulationAPI.unsilence`

```python
def unsilence(self, board: Board) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/unsilence`.

The board answers again after `silence`.

**Args**

- `board`: `MOTOR` or `LED`, a board this scope has.

**Raises**

- `ArgumentRefusedError`: `'needs_simulated_scope'`; `'not_offered'`, `board` is not a `Board`; `'fault_unknown'`; `'not_injectable_on_board'` where `silence` is, and on the FX2, whose stream does not resume.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `needs_simulated_scope`, `not_offered`, `fault_unknown`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="SimulationAPI.withhold_chunk"></a>
### `SimulationAPI.withhold_chunk`

```python
def withhold_chunk(self, chunk: FrameChunk, frames: int) -> None
```

Marks: enters: `guarded_write`.  
Route: `POST /api/v1/scope/simulation/withhold_chunk`.

The camera's next `frames` frames arrive without their `chunk`.

As a Basler frame arrives whose chunk the driver could not read:
the frame is delivered, and only that one fact of it is missing.
`clear` takes back what no frame has met yet.

**Args**

- `chunk`: The chunk withheld.
- `frames`: How many frames lose it, 1 or more.

**Raises**

- `ArgumentRefusedError`: `'not_offered'` for `chunk`; `'needs_simulated_scope'`; `'not_a_number'` or `'fault_bound'` for fewer than 1 frame; `'not_injectable_on_board'` on the FX2, whose frames carry no chunks.

**Outcomes by REST status**

- 409: [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `not_offered`, `needs_simulated_scope`, `fault_bound`, `not_injectable_on_board`
- 503: [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="AppliedAutoGain"></a>
## `lumascope.AppliedAutoGain`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`CameraAPI.applied_auto_gain_for`](#CameraAPI.applied_auto_gain_for).

What a stored auto-gain preference becomes on the attached camera (`applied_auto_gain_for`).

**Fields**

- <a id="AppliedAutoGain.applied"></a>`applied`: `bool` -- Whether the camera runs auto-gain: `stored`, and off on a camera without hardware auto-gain.
- <a id="AppliedAutoGain.capped"></a>`capped`: `bool` -- Whether `applied` differs from `stored`.
- <a id="AppliedAutoGain.stored"></a>`stored`: `bool` -- Whether the channel stores auto-gain on, unchanged.

<a id="AppliedExposure"></a>
## `lumascope.AppliedExposure`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`CameraAPI.applied_exposure_ms_for`](#CameraAPI.applied_exposure_ms_for).

What a stored exposure becomes on the attached camera, in ms (`applied_exposure_ms_for`).

**Fields**

- <a id="AppliedExposure.applied_ms"></a>`applied_ms`: `float` -- The exposure the camera is given, in ms: `stored_ms` held to the camera's exposure range, or `stored_ms` itself when no camera publishes one.
- <a id="AppliedExposure.capped"></a>`capped`: `bool` -- Whether `applied_ms` differs from `stored_ms`.
- <a id="AppliedExposure.stored_ms"></a>`stored_ms`: `float` -- The exposure the channel stores, in ms, unchanged.

<a id="AppliedGain"></a>
## `lumascope.AppliedGain`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`CameraAPI.applied_gain_db_for`](#CameraAPI.applied_gain_db_for).

What a stored gain becomes on the attached camera, in dB (`applied_gain_db_for`).

**Fields**

- <a id="AppliedGain.applied_db"></a>`applied_db`: `float` -- The gain the camera is given, in dB: `stored_db` held to the camera's gain range, or `stored_db` itself when no camera publishes one.
- <a id="AppliedGain.capped"></a>`capped`: `bool` -- Whether `applied_db` differs from `stored_db`.
- <a id="AppliedGain.stored_db"></a>`stored_db`: `float` -- The gain the channel stores, in dB, unchanged.

<a id="AutoGainLock"></a>
## `lumascope.AutoGainLock`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`CameraAPI.lock_auto_gain`](#CameraAPI.lock_auto_gain), [`ScopeSession.channel_auto_gain_lock`](#ScopeSession.channel_auto_gain_lock).

The result of locking an auto-gain arm.

**Fields**

- <a id="AutoGainLock.ceiling_ms"></a>`ceiling_ms`: `float | None = None` -- The exposure ceiling the camera was armed with, in ms, the arm's `max_exposure_ms` within the camera's range; None when the arm had none.
- <a id="AutoGainLock.exposure_ms"></a>`exposure_ms`: `float | None = None` -- The exposure the auto loop reached, in ms, written back as the manual exposure; None when `state` is None or `FAILED`.
- <a id="AutoGainLock.gain_db"></a>`gain_db`: `float | None = None` -- The gain the auto loop reached, in dB, written back as the manual gain; None exactly when `exposure_ms` is.
- <a id="AutoGainLock.settings"></a>`settings`: `AutoGainSettings | None = None` -- The auto-gain settings the arm was armed with, used to re-arm it; None when no arm was recorded.
- <a id="AutoGainLock.state"></a>`state`: `AutoGainConvergence | None` -- Where the arm landed; None when no arm was recorded, so nothing was locked and nothing was written to the camera.
- <a id="AutoGainLock.stored_exposure_ms"></a>`stored_exposure_ms`: `float | None = None` -- The exposure a caller stores as the channel's manual setting after the lock: `exposure_ms` raised to the arm's `min_exposure_ms`, so a stored setting never makes near-black captures of ordinary scenes; `exposure_ms` keeps what the camera reached. None when `exposure_ms` is.

<a id="AutoGainSettings"></a>
## `lumascope.AutoGainSettings`

A record ([`to_dict()`](#to_dict)).  
Held in: [`AutoGainLock.settings`](#AutoGainLock.settings).  
Taken by: [`CameraAPI.apply`](#CameraAPI.apply), [`CameraAPI.set_auto_gain`](#CameraAPI.set_auto_gain).

What the camera's auto-gain aims for, and the bounds it settles in.

Building one judges nothing; the member that takes it (`set_auto_gain`,
`apply`) refuses a field outside its range, `'out_of_range'`, and a
minimum gain above the maximum, `'gain_range_inverted'`.

**Fields**

- <a id="AutoGainSettings.max_exposure_ms"></a>`max_exposure_ms`: `float | None = None` -- The longest exposure the loop may set, in ms, above 0; None for the camera's own longest.
- <a id="AutoGainSettings.max_gain_db"></a>`max_gain_db`: `float` -- The highest gain the loop may set, in dB, at least `min_gain_db`.
- <a id="AutoGainSettings.min_exposure_ms"></a>`min_exposure_ms`: `float | None = None` -- The exposure at or below which a lock with gain at its minimum is `AT_MINIMUM`, in ms, above 0; None for no floor. Under `MINIMIZE_EXPOSURE` it is also the loop's lower exposure bound; under `MINIMIZE_GAIN` the loop may go below it, to the camera's shortest.
- <a id="AutoGainSettings.min_gain_db"></a>`min_gain_db`: `float` -- The lowest gain the loop may set, in dB, 0 or more.
- <a id="AutoGainSettings.profile"></a>`profile`: `AutoGainProfile = AutoGainProfile.MINIMIZE_GAIN` -- Which axis the loop moves first. `MINIMIZE_GAIN`, the default, is the profile every arm ran under before a channel's arm chose one; a channel's own arm takes its class's.
- <a id="AutoGainSettings.target_brightness"></a>`target_brightness`: `float` -- The brightness the loop drives the frame to, a fraction of full scale: above 0, at most 1.

<a id="AxisLimits"></a>
## `lumascope.AxisLimits`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`MotionAPI.axis_limits`](#MotionAPI.axis_limits).

An axis's travel, in um: a move outside it is refused.

**Fields**

- <a id="AxisLimits.max_um"></a>`max_um`: `float` -- The highest position the axis may be moved to, in um.
- <a id="AxisLimits.min_um"></a>`min_um`: `float` -- The lowest position the axis may be moved to, in um.

<a id="AxisPosition"></a>
## `lumascope.AxisPosition`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`MotionAPI.axis_positions`](#MotionAPI.axis_positions).  
Held in: [`PositionChanged.at`](#PositionChanged.at), [`Status.axes`](#Status.axes).  
Handed to a callback of: [`MotionAPI.add_position_listener`](#MotionAPI.add_position_listener), [`MotionAPI.remove_position_listener`](#MotionAPI.remove_position_listener).

One stage axis's state and its position, read together: X, Y or Z.

The turret has a slot, not a position: `TurretStatus`.

**Fields**

- <a id="AxisPosition.position_um"></a>`position_um`: `float | None` -- The axis's last reported position, in um. None unless the axis is IDLE or MOVING: an axis whose reference is lost or still being established keeps answering the last number it reported, and a caller writing a position into a file must not be handed it.
- <a id="AxisPosition.state"></a>`state`: `AxisState` -- The axis's `AxisState`.

<a id="BringUpRecord"></a>
## `lumascope.BringUpRecord`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.bring_up_record`](#ScopeSession.bring_up_record).

What bring-up found, substituted and set aside.

| Member | Summary |
|---|---|
| [`missing`](#BringUpRecord.missing) | The parts this scope should have and lacks. |

**Fields**

- <a id="BringUpRecord.parts"></a>`parts`: `tuple[PartStatus, ...]` -- Each part bring-up looked for, and whether it came up.
- <a id="BringUpRecord.settings_set_aside"></a>`settings_set_aside`: `SettingsSetAside | None = None` -- The user's settings file that could not be used, and why; None when it was used.
- <a id="BringUpRecord.substitutions"></a>`substitutions`: `tuple[Substitution, ...] = ()` -- Each saved setting the camera could not take, with what ran in its place; empty when none was substituted.

<a id="BringUpRecord.missing"></a>
### `BringUpRecord.missing`

```python
missing: tuple[PartStatus, ...]  # property
```

Marks: reads (changes nothing).  
Raises nothing.

The parts this scope should have and lacks.

<a id="BuildResult"></a>
## `lumascope.BuildResult`

A record ([`to_dict()`](#to_dict)).  
Held in: [`BuildStep.result`](#BuildStep.result).

What a stitch, z-projection, composite or video build made.

**Fields**

- <a id="BuildResult.artifact_paths"></a>`artifact_paths`: `tuple[pathlib.Path, ...]` -- Each file it made, where it landed.
- <a id="BuildResult.degraded_outputs"></a>`degraded_outputs`: `tuple[DegradedOutput, ...]` -- The files a fallback algorithm made; empty when none.
- <a id="BuildResult.excluded_inputs"></a>`excluded_inputs`: `tuple[ExcludedInput, ...]` -- The files of each kind in the folder the build did not take (a stitch's per-tile composites), not counting its own earlier outputs; empty when none. The message names them, with the route to their output where there is one.
- <a id="BuildResult.message"></a>`message`: `str` -- The outcome in words, with what was skipped and why.
- <a id="BuildResult.output_root"></a>`output_root`: `pathlib.Path` -- The folder it read and wrote under.

<a id="BuildStep"></a>
## `lumascope.BuildStep`

A record ([`to_dict()`](#to_dict)).  
Held in: [`BuildsResult.built`](#BuildsResult.built).

One build `build` ran, and what it made.

**Fields**

- <a id="BuildStep.operation"></a>`operation`: `PostProcessingOperation` -- The build.
- <a id="BuildStep.result"></a>`result`: `BuildResult` -- What it made.

<a id="BuildsResult"></a>
## `lumascope.BuildsResult`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingAPI.build`](#PostProcessingAPI.build), [`PostProcessingAPI.start_build`](#PostProcessingAPI.start_build).

What `build` made.

**Fields**

- <a id="BuildsResult.built"></a>`built`: `tuple[BuildStep, ...]` -- Each build run and what it made, in the order run.
- <a id="BuildsResult.message"></a>`message`: `str` -- Each build's outcome in words, in the order run.
- <a id="BuildsResult.skipped"></a>`skipped`: `tuple[SkippedBuild, ...]` -- Each build that had nothing to do, and why.

<a id="CameraLimits"></a>
## `lumascope.CameraLimits`

A record ([`to_dict()`](#to_dict)).  
Held in: [`ScopeCapabilities.camera_limits`](#ScopeCapabilities.camera_limits).

The frames the attached camera takes, read once at connect.

`set_frame_size` holds a frame side outside them to them before it
reaches the camera, and tells it. A limit the camera does not declare
is None, and that end is not held.

**Fields**

- <a id="CameraLimits.frame_max"></a>`frame_max`: `FrameSize | None` -- The largest frame the scope delivers, unbinned: the smallest of the camera profile's sensor size, what the camera reports at connect (times its binning then), and the model's largest frame (a lens that images less than the sensor), each where it is known; None when none is. `set_frame_size` divides it by the binning in force.
- <a id="CameraLimits.frame_min"></a>`frame_min`: `FrameSize | None` -- The smallest frame the camera delivers: its profile's alignment (`set_frame_size` crops a larger hardware window back to it).

<a id="CameraLink"></a>
## `lumascope.CameraLink`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`DiagnosticsAPI.read_camera_link`](#DiagnosticsAPI.read_camera_link).

The camera's link to the host, read live; each field None where the
camera does not report it.

**Fields**

- <a id="CameraLink.inter_packet_delay"></a>`inter_packet_delay`: `int | None` -- GigE's inter-packet delay, in the camera's ticks.
- <a id="CameraLink.link_speed"></a>`link_speed`: `float | None` -- The negotiated speed, in `link_speed_unit`, never converted: GenICam's DeviceLinkSpeed has a unit that varies by Basler model, and libusb reports the FX2's in Mbps. A speed whose camera declares no unit is None with its unit, a number no caller could read.
- <a id="CameraLink.link_speed_unit"></a>`link_speed_unit`: `str | None` -- The unit the camera declares for `link_speed`.
- <a id="CameraLink.packet_size_bytes"></a>`packet_size_bytes`: `int | None` -- GigE's stream packet size.
- <a id="CameraLink.transport"></a>`transport`: `str | None` -- `'USB3'`, `'GigE'` or `'USB2'`; the SDK's own name when it is none of these.

<a id="CameraSettingLimits"></a>
## `lumascope.CameraSettingLimits`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`CameraAPI.setting_limits`](#CameraAPI.setting_limits).

The gain and exposure the attached camera takes now (`CameraAPI.setting_limits`).

Read from the camera when it connects and again after each change of its
readout, since these move with it: the exposure floor rises from Mono8
to Mono12 on the Baslers and falls at binning 2 on the IDS. A limit the
camera does not declare is None, and that end is not checked.

**Fields**

- <a id="CameraSettingLimits.analog_gain_max_db"></a>`analog_gain_max_db`: `float | None` -- The most gain before a digital stage, in dB, past which the camera multiplies digitized values and the noise with the signal: the analog maximum the camera's profile documents, or, for a camera whose profile states no digital stage, its gain maximum (all its gain is analog); None for a camera with a digital stage and no documented split.
- <a id="CameraSettingLimits.exposure_max_ms"></a>`exposure_max_ms`: `float | None` -- The longest exposure the camera takes, in ms.
- <a id="CameraSettingLimits.exposure_min_ms"></a>`exposure_min_ms`: `float | None` -- The shortest exposure the camera takes, in ms.
- <a id="CameraSettingLimits.gain_max_db"></a>`gain_max_db`: `float | None` -- The most gain the camera applies, digital stage included, in dB.
- <a id="CameraSettingLimits.gain_min_db"></a>`gain_min_db`: `float | None` -- The least gain the camera takes, in dB.

<a id="CameraSettingsInEffect"></a>
## `lumascope.CameraSettingsInEffect`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`CameraAPI.apply`](#CameraAPI.apply).

The gain and the exposure on the camera after a write (`apply`).

Each differs from the request when it was past the camera's range or
the camera snapped it.

**Fields**

- <a id="CameraSettingsInEffect.exposure_ms"></a>`exposure_ms`: `float | None` -- The exposure now in effect, in ms; None when it is not known (`set_exposure_ms` says when) or the write asked for none.
- <a id="CameraSettingsInEffect.gain_db"></a>`gain_db`: `float | None` -- The gain now in effect, in dB; None when it is not known (`set_gain_db` says when) or the write asked for none.

<a id="CaptureTally"></a>
## `lumascope.CaptureTally`

A record ([`to_dict()`](#to_dict)).  
Held in: [`RunOutcome.captures`](#RunOutcome.captures).

The captures a run was asked for, and what became of each.

Counted once per (scan, step): a scan that is run again after a
transient failure re-captures its earlier steps in place of the first
attempt's, so a retry never counts a capture twice. A blown or a dark
frame is captured -- the camera delivered it -- and is counted again,
by its step, among `saturated` or `dark`.

**Fields**

- <a id="CaptureTally.asked"></a>`asked`: `int` -- Captures the run was asked for: scans times steps for a run that saves images, 0 for one that saves none (an autofocus scan, a standalone autofocus).
- <a id="CaptureTally.captured"></a>`captured`: `int` -- Captures that produced an image.
- <a id="CaptureTally.dark"></a>`dark`: `tuple[StepFrames, ...]` -- Each step with a dark frame and how many, in the same order.
- <a id="CaptureTally.failed"></a>`failed`: `tuple[FailedCapture, ...]` -- Captures that produced none, in the order they failed. `asked - captured - len(failed)` were never reached.
- <a id="CaptureTally.saturated"></a>`saturated`: `tuple[StepFrames, ...]` -- Each step with a blown frame and how many, in the order of the scan they were first in, then of the step.

<a id="CapturedStill"></a>
## `lumascope.CapturedStill`

In-process only: `image` has no wire form.  
Returned by: [`ScopeSession.capture_still`](#ScopeSession.capture_still).

One captured still: its pixels and the instrument's record of them, together.

Handed back by the grab that took them, so no caller reads a frame's
record from a slot the next capture replaces. Two are equal only when
they are the same still.

| Member | Summary |
|---|---|
| [`significant_bits`](#CapturedStill.significant_bits) | The depth of `image`: 8 for an 8-bit array, else the bits its sum can reach; a single frame is its own depth. |

**Fields**

- <a id="CapturedStill.image"></a>`image`: `ndarray` -- The captured array, read-only: the frame, a sum, or its 8-bit rendering.
- <a id="CapturedStill.record"></a>`record`: `FrameRecord` -- The instrument's account of the frame (`FrameRecord`).

<a id="CapturedStill.significant_bits"></a>
### `CapturedStill.significant_bits`

```python
significant_bits: int  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

The depth of `image`: 8 for an 8-bit array, else the bits its sum
can reach; a single frame is its own depth.

The one depth rule every save, evidence and display consumer
shares, from the frame's own record: a depth read later from the
camera describes the camera then, not this frame. A saved still
records the same depth (`SavedStill.significant_bits`).

<a id="CellCountFilters"></a>
## `lumascope.CellCountFilters`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CellCountMethod.filters`](#CellCountMethod.filters).

Which regions a count keeps, each bound checked as the filters are built.

**Raises**

- `PostProcessingRefusedError`: `'method_invalid'`, a filter that is not a `FilterBounds`, a bound that is not a number or None, a sphericity bound outside 0 to 1 or an intensity bound outside 0 to 100, or a min above its max; the message names the filter.

**Fields**

- <a id="CellCountFilters.area_um2"></a>`area_um2`: `FilterBounds = FilterBounds()` -- A region's area, in square um.
- <a id="CellCountFilters.intensity_max_pct"></a>`intensity_max_pct`: `FilterBounds = FilterBounds(min=0, max=100)` -- A region's brightest pixel, in percent of full scale.
- <a id="CellCountFilters.intensity_mean_pct"></a>`intensity_mean_pct`: `FilterBounds = FilterBounds(min=0, max=100)` -- A region's mean pixel, in percent of full scale.
- <a id="CellCountFilters.intensity_min_pct"></a>`intensity_min_pct`: `FilterBounds = FilterBounds(min=0, max=100)` -- A region's darkest pixel, in percent of full scale.
- <a id="CellCountFilters.perimeter_um"></a>`perimeter_um`: `FilterBounds = FilterBounds()` -- A region's perimeter, in um.
- <a id="CellCountFilters.sphericity"></a>`sphericity`: `FilterBounds = FilterBounds(min=0.0, max=1.0)` -- How round a region is, 4 pi times its area over its perimeter squared: 1 for a circle, toward 0 for a long or ragged one, -1 for a region with no perimeter.

<a id="CellCountImage"></a>
## `lumascope.CellCountImage`

In-process only: `pixels` has no wire form.  
Taken by: [`PostProcessingAPI.preview_cell_count`](#PostProcessingAPI.preview_cell_count).

An image to count, with what its pixels mean: one value, so the depth
and the channel cannot be dropped from the pixels or mismatched with them.

**Fields**

- <a id="CellCountImage.channel"></a>`channel`: `str | None` -- The channel the image was taken in, by this release's key, or None when it states none. An image of a channel is shown in its color and counted as its mono.
- <a id="CellCountImage.pixels"></a>`pixels`: `ndarray` -- The stored pixels, values verbatim (right-aligned, dtype kept).
- <a id="CellCountImage.significant_bits"></a>`significant_bits`: `int` -- Their payload depth, by which a 16-bit image is scaled to the 8 bits the count reads.

<a id="CellCountMethod"></a>
## `lumascope.CellCountMethod`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingAPI.default_cell_count_method`](#PostProcessingAPI.default_cell_count_method), [`PostProcessingAPI.load_cell_count_method`](#PostProcessingAPI.load_cell_count_method).  
Taken by: [`PostProcessingAPI.cell_count_size_scale`](#PostProcessingAPI.cell_count_size_scale), [`PostProcessingAPI.count_cells`](#PostProcessingAPI.count_cells), [`PostProcessingAPI.preview_cell_count`](#PostProcessingAPI.preview_cell_count), [`PostProcessingAPI.save_cell_count_method`](#PostProcessingAPI.save_cell_count_method), [`PostProcessingAPI.start_count_cells`](#PostProcessingAPI.start_count_cells).

How a count finds and keeps cells, checked as it is built.

`CellCountMethod()` is the default method
(`PostProcessingAPI.default_cell_count_method`). It
sets no scale, so each image is counted at the scale it states, and no
size filter, so an image that states none is counted in pixels.

**Raises**

- `PostProcessingRefusedError`: `'method_invalid'`, a `pixels_per_um` that is not a positive number or None (0 or below counts nothing, NaN writes NaN areas), a `fluorescent_mode` that is not True or False, a `threshold_pct` that is not a number from 0 to 100, or `filters` that is not a `CellCountFilters`; the message names the field.

**Fields**

- <a id="CellCountMethod.filters"></a>`filters`: `CellCountFilters = CellCountFilters()` -- Which regions are kept.
- <a id="CellCountMethod.fluorescent_mode"></a>`fluorescent_mode`: `bool = True` -- Bright cells on a dark field; False inverts the image first.
- <a id="CellCountMethod.pixels_per_um"></a>`pixels_per_um`: `float | None = None` -- The scale every image is counted at, in camera pixels per um; None counts each image at its own scale.
- <a id="CellCountMethod.threshold_pct"></a>`threshold_pct`: `float = 20` -- The brightness that separates a cell from the field, in percent of full scale.

<a id="CellCountPreview"></a>
## `lumascope.CellCountPreview`

In-process only: `image` has no wire form.  
Returned by: [`PostProcessingAPI.preview_cell_count`](#PostProcessingAPI.preview_cell_count).

One image counted by a method, its kept regions outlined (`preview_cell_count`).

**Fields**

- <a id="CellCountPreview.counts"></a>`counts`: `CellCounts` -- What the count measured.
- <a id="CellCountPreview.image"></a>`image`: `np.ndarray` -- The image with the kept regions' outlines drawn on it.

<a id="CellCountResult"></a>
## `lumascope.CellCountResult`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingAPI.count_cells`](#PostProcessingAPI.count_cells), [`PostProcessingAPI.start_count_cells`](#PostProcessingAPI.start_count_cells).

What a cell count wrote.

**Fields**

- <a id="CellCountResult.counted"></a>`counted`: `int` -- How many images it counted.
- <a id="CellCountResult.left_out"></a>`left_out`: `tuple[LeftOutImage, ...]` -- Each image in the folder it did not count, and why; empty when none.
- <a id="CellCountResult.message"></a>`message`: `str` -- The outcome in words, naming each image left out.
- <a id="CellCountResult.method_path"></a>`method_path`: `pathlib.Path` -- The method it counted by, written beside the results as a method file `load_cell_count_method` reads.
- <a id="CellCountResult.results_path"></a>`results_path`: `pathlib.Path` -- The results table it wrote.

<a id="CellCountSizeScale"></a>
## `lumascope.CellCountSizeScale`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingAPI.cell_count_size_scale`](#PostProcessingAPI.cell_count_size_scale).

The scale an image is counted at, and what its size sliders stand for.

**Fields**

- <a id="CellCountSizeScale.area"></a>`area`: `SizeSliderStops` -- The area slider's stops.
- <a id="CellCountSizeScale.perimeter"></a>`perimeter`: `SizeSliderStops` -- The perimeter slider's stops.
- <a id="CellCountSizeScale.pixels_per_um"></a>`pixels_per_um`: `float | None` -- The pixels per um the count measures at, or None when it counts in pixels.

<a id="CellCounts"></a>
## `lumascope.CellCounts`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CellCountPreview.counts`](#CellCountPreview.counts).

What a cell count measured in one image: the values of its row in `results.csv`.

**Fields**

- <a id="CellCounts.num_cells"></a>`num_cells`: `int` -- The regions the method kept.
- <a id="CellCounts.total_object_area_px2"></a>`total_object_area_px2`: `float` -- Their area, in square pixels.
- <a id="CellCounts.total_object_area_um2"></a>`total_object_area_um2`: `float | None` -- Their area, in square um; None when the image was counted in pixels, with no scale.
- <a id="CellCounts.total_object_intensity"></a>`total_object_intensity`: `float` -- Their area in pixels times their mean intensity in percent of full scale, so it does not change with the scale.

<a id="Change"></a>
## `lumascope.Change`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ImagingAPI.recorded_changes`](#ImagingAPI.recorded_changes).  
Held in: [`Judgment.change`](#Judgment.change).

The last recorded change of one source, and the facts a frame is judged against.

Frames do not consume it: it stays the source's change until the
source's next change replaces it, so a capture long after can still say
how long after the change its frame came.

**Fields**

- <a id="Change.at_seq"></a>`at_seq`: `int` -- The last frame the camera's driver had been handed when the change was recorded, a frame still in a host queue included; for a move, once in force, when its stop was stamped. A frame at or before it predates the change and is not counted. An ordinal, not a clock reading: it only goes up.
- <a id="Change.credits"></a>`credits`: `tuple[Credit, ...]` -- The frames counted toward it, in the order counted, until its rule's `skip` was met.
- <a id="Change.earliest_ns"></a>`earliest_ns`: `int` -- The scope's steady clock (`ScopeSession.host_steady_ns`) of the earliest moment the change could have reached the hardware: a write's start, as its writer stamped it, since the register may change anywhere inside the write; for a move, once in force, the start of the last read that saw its axis still moving, else `written_ns`. A lag measured from here is never short.
- <a id="Change.ended_seq"></a>`ended_seq`: `int | None = None` -- The last frame the camera's driver had been handed when what the change waits for ended before its count was met: turning the auto-gain loop off ends the settle its arm recorded, since there is no loop left to settle. None while it has not ended.
- <a id="Change.in_force_ns"></a>`in_force_ns`: `int | None` -- The scope's steady clock (`ScopeSession.host_steady_ns`) when the axis state the settle check reads became settled, stamped by the motion API; None until then, and for a change that does not wait on an axis.
- <a id="Change.needs_in_force"></a>`needs_in_force`: `bool` -- A motion source the axis must also settle for: the frame count alone does not end its wait.
- <a id="Change.rule"></a>`rule`: `FrameRule` -- Its source's count and where it came from, as they stood when the change was recorded.
- <a id="Change.source"></a>`source`: `FrameValiditySource` -- What changed.
- <a id="Change.written_ns"></a>`written_ns`: `int` -- The scope's steady clock (`ScopeSession.host_steady_ns`) when the change was recorded: after a camera register or LED write returns, and before a move starts.

<a id="ChannelIdentity"></a>
## `lumascope.ChannelIdentity`

A record ([`to_dict()`](#to_dict)).  
Held in: [`Lumascope.channel_identity`](#Lumascope.channel_identity).

The resolved per-unit identity snapshot.

**Fields**

- <a id="ChannelIdentity.channels"></a>`channels`: `tuple[ChannelRecord, ...]` -- The unit's channel records, in the release's order; empty when `source` is `UNRESOLVED`.
- <a id="ChannelIdentity.filterset"></a>`filterset`: `str` -- The name of the unit's filterset: its board block's `Filterset`, else its model's row's; an empty string where neither names one.
- <a id="ChannelIdentity.model"></a>`model`: `str | None` -- The scope model the resolver settled on, whichever rung answered: the override, else the model the board reports, else the operator's selection -- the only identity an FX2 scope has, since it cannot report its own. A model the catalog lacks is still carried: with the stock module's channels, or with none when an override names it; None means there was no model at all. The channels, the capabilities and the saved files name this model.
- <a id="ChannelIdentity.model_named_by_board"></a>`model_named_by_board`: `bool` -- Whether the motor board named the model itself, so the board's name outranked the operator's selection: every EL-0940 board answering FULLINFO, the LS720's board, every OEM unit. Such a scope runs as the board's model at every start, whatever is selected. False where the selection decided: a Classic FX2, which has no board to ask, and a simulated scope built as the selection.
- <a id="ChannelIdentity.source"></a>`source`: `IdentitySource` -- Which rung answered: `MOTORCONFIG` (the unit's own block, authoritative and complete when present), `SCOPES` (the model's rows, what a pre-block unit of this model has), `STOCK` (the model is one the catalog does not list, an OEM unit's own name, so the rows are those of the stock optics module, which every OEM unit carries), or `UNRESOLVED` (no block and no model, or an override naming a model the catalog lacks; `channels` is then empty).

<a id="ChannelRecord"></a>
## `lumascope.ChannelRecord`

A record ([`to_dict()`](#to_dict)).  
Held in: [`ChannelIdentity.channels`](#ChannelIdentity.channels), [`ScopeModel.channels`](#ScopeModel.channels).

Identity of one channel on one unit.

**Fields**

- <a id="ChannelRecord.background"></a>`background`: `Background` -- Whether the channel's field of view is bright or dark, from its catalog record.
- <a id="ChannelRecord.display_name"></a>`display_name`: `str | None` -- The unit's name for the channel, free to change: a rename touches this field and nothing stored. None for a fluorescence channel a board's Channels block names by its excitation alone.
- <a id="ChannelRecord.excitation_nm"></a>`excitation_nm`: `float | None` -- The excitation wavelength, in nm, and the number a fluorescence key names (`Ex<nm>`). None for broadband transmitted light and for a channel with no LED.
- <a id="ChannelRecord.key_name"></a>`key_name`: `str` -- The stable name the channel is stored under (settings block keys, a protocol file's Color column, file name tokens, the metadata's `channel`); it never changes when a channel is renamed.
- <a id="ChannelRecord.label"></a>`label`: `str` -- What the channel is called wherever it is shown or written: a fluorescence channel's excitation (`'405 nm'`), any other channel's `display_name`.
- <a id="ChannelRecord.led_addresses"></a>`led_addresses`: `tuple[int, ...]` -- The LED board addresses this channel drives, empty for a channel with no LED (luminescence). A tuple because a channel may drive several switches as one; every shipped row carries zero or one.
- <a id="ChannelRecord.modality"></a>`modality`: `Modality` -- The kind of light the channel images, from the release's channel catalog.

<a id="ChannelSettings"></a>
## `lumascope.ChannelSettings`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`Protocol.channel_settings`](#Protocol.channel_settings), [`ScopeSession.channel_settings`](#ScopeSession.channel_settings), [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings).

One channel's settings, each typed: as the session holds them, or as a protocol's Layer Settings row names them.

Read from the session (`ScopeSession.channel_settings`), every field
is the channel's stored value; None is that value where the setting
takes None (`acquire` nothing, `focus_z_um` never saved,
`display_color` no override), and None for a setting the
channel does not carry (stimulation is a fluorescence channel's; the
composite threshold a fluorescence or luminescence channel's).

As a Layer Settings row (`Protocol.channel_settings`), a field is None
where its cell is blank, where a row inferred from the channel's first
step cannot supply it, and for every field the row has no column for
(`focus_z_um` onwards): applied, the channel keeps what it holds.

A field's range is its setting's row in the reference's Settings table
(`stim_frequency_hz` is `<channel>.stim_config.frequency`); a value
outside it is refused where it is written.

**Fields**

- <a id="ChannelSettings.acquire"></a>`acquire`: `AcquireMode | None` -- What the channel captures; None, nothing.
- <a id="ChannelSettings.auto_gain"></a>`auto_gain`: `bool | None = None` -- The camera's auto-gain is on.
- <a id="ChannelSettings.autofocus"></a>`autofocus`: `bool | None = None` -- A step of the channel autofocuses.
- <a id="ChannelSettings.composite_brightness_threshold_pct"></a>`composite_brightness_threshold_pct`: `float | None = None` -- The brightness, as a percentage of full scale, below which the channel's pixels add nothing to a composite.
- <a id="ChannelSettings.display_color"></a>`display_color`: `str | None = None` -- The user's override of the channel's color, as `'#rrggbb'`; None, no override, so the channel is shown in the unit's color, else the release's (`ScopeSession.channel_colors`).
- <a id="ChannelSettings.exposure_ms"></a>`exposure_ms`: `float | None = None` -- The camera exposure, in ms.
- <a id="ChannelSettings.false_color"></a>`false_color`: `bool | None = None` -- The channel's image is false-colored.
- <a id="ChannelSettings.focus_z_um"></a>`focus_z_um`: `float | None = None` -- The Z saved as the channel's focus, in micrometers.
- <a id="ChannelSettings.frames_summed"></a>`frames_summed`: `int | None = None` -- How many frames a capture sums.
- <a id="ChannelSettings.gain_db"></a>`gain_db`: `float | None = None` -- The camera gain, in dB.
- <a id="ChannelSettings.illumination_ma"></a>`illumination_ma`: `float | None = None` -- The LED current, in mA.
- <a id="ChannelSettings.stim_enabled"></a>`stim_enabled`: `bool | None = None` -- The channel stimulates.
- <a id="ChannelSettings.stim_frequency_hz"></a>`stim_frequency_hz`: `float | None = None` -- The stimulation's pulse rate, in Hz.
- <a id="ChannelSettings.stim_illumination_ma"></a>`stim_illumination_ma`: `float | None = None` -- The stimulation's LED current, in mA.
- <a id="ChannelSettings.stim_pulse_count"></a>`stim_pulse_count`: `int | None = None` -- How many pulses a stimulation gives.
- <a id="ChannelSettings.stim_pulse_width_ms"></a>`stim_pulse_width_ms`: `float | None = None` -- Each stimulation pulse's length, in ms.
- <a id="ChannelSettings.video_duration_s"></a>`video_duration_s`: `float | None = None` -- How long a video step of the channel records, in s.

<a id="ChannelSliderMaxima"></a>
## `lumascope.ChannelSliderMaxima`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.channel_slider_maxima`](#ScopeSession.channel_slider_maxima).

Where one channel's manual sliders stop: display hints, never a bound.

Each is the connected part's cap narrowed to the channel's manual ceiling,
so a slider stops at a useful range while a typed value still reaches
past it, up to what the camera or the LED board can be
asked for. A value above that limit is refused by its writer
(`CameraAPI.set_exposure_ms`, the illumination and settings writers),
never by this record.

**Fields**

- <a id="ChannelSliderMaxima.slider_max_exposure_ms"></a>`slider_max_exposure_ms`: `float | None` -- The exposure slider's maximum, in milliseconds; None with no camera connected, or while its range is not known (`CameraAPI.setting_limits` raises).
- <a id="ChannelSliderMaxima.slider_max_gain_db"></a>`slider_max_gain_db`: `float | None` -- The gain slider's maximum, in dB: the camera's gain maximum now (`CameraAPI.setting_limits`); None with no camera connected, or while its range is not known.
- <a id="ChannelSliderMaxima.slider_max_illumination_ma"></a>`slider_max_illumination_ma`: `int | None` -- The illumination slider's maximum, in mA; None with no LED board, or for a channel with no LED on this scope (luminescence).

<a id="ClockMapping"></a>
## `lumascope.ClockMapping`

A record ([`to_dict()`](#to_dict)).  
Held in: [`FrameRecord.clock_mapping`](#FrameRecord.clock_mapping).

The camera's timestamp clock against the host's steady and wall clocks, measured once.

The host latches the camera's clock between two reads of the scope's
steady clock (`ScopeSession.host_steady_ns`); the latch fell somewhere inside
that bracket, so its middle is the host time the latched value belongs to
and half its width is how far off that can be. The read of the latched
value comes after the bracket and is no part of it. The host's wall
clock is read immediately before the bracket, outside it, so the
bracket's width stays the latch's own, and is carried to the bracket's
middle by the steady clock.

**Fields**

- <a id="ClockMapping.camera_ticks"></a>`camera_ticks`: `int` -- The camera's clock the latch latched.
- <a id="ClockMapping.host_ns"></a>`host_ns`: `int` -- The scope's steady clock (`ScopeSession.host_steady_ns`) at the middle of the bracket.
- <a id="ClockMapping.tick_hz"></a>`tick_hz`: `int` -- Ticks per second of the camera's clock, read from `ScopeCapabilities.camera_timestamp_tick_hz`.
- <a id="ClockMapping.uncertainty_ns"></a>`uncertainty_ns`: `int` -- Half the bracket.
- <a id="ClockMapping.wall_ns"></a>`wall_ns`: `int` -- The host's wall clock (`time.time_ns()`) at `host_ns`.

<a id="ControlSession"></a>
## `lumascope.ControlSession`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.acting_in_control`](#ScopeSession.acting_in_control), [`ScopeSession.control`](#ScopeSession.control), [`ScopeSession.end_control`](#ScopeSession.end_control), [`ScopeSession.take_back_control`](#ScopeSession.take_back_control).  
Held in: [`Status.control`](#Status.control).

The one client controlling the scope: what it was taken as, and by whom.

Carries no id: the id `take_control` returns is the only proof of
holding, and only the taker has it, so no reader of this record -- a
wire client, a plugin, the GUI -- can act as the holder.

**Fields**

- <a id="ControlSession.name"></a>`name`: `str` -- The name the client took it with, for the person at the scope.
- <a id="ControlSession.taken_at_epoch_s"></a>`taken_at_epoch_s`: `float` -- When it was taken, as `time.time()`.
- <a id="ControlSession.taken_by"></a>`taken_by`: `Caller` -- The host the take came through.

<a id="ControlsLock"></a>
## `lumascope.ControlsLock`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.controls_lock`](#ScopeSession.controls_lock).  
Held in: [`Status.lock`](#Status.lock).

Which of a person's controls the Session locks now, and why.

The Session's editing policy for the controls a person works, not an
API refusal: a REST client may still make any call the API accepts,
and what the API refuses it refuses whatever this says.

| Member | Summary |
|---|---|
| [`controls_locked`](#ControlsLock.controls_locked) | True while the whole control surface locks: the run surface is held, or a recording is live. |
| [`named`](#ControlsLock.named) | The sentence for what locks the controls now, None while nothing does. |
| [`run_lockout`](#ControlsLock.run_lockout) | True while something holds the run surface: `run_named` or `control_named`. |

**Fields**

- <a id="ControlsLock.control_named"></a>`control_named`: `str | None` -- The control session held, as a sentence a person reads; None while none is. It holds the run surface too, the holder's own run included.
- <a id="ControlsLock.recording"></a>`recording`: `bool` -- Whether a manual recording is live. Its drain is not: a draining recording frees the controls while its claim still refuses new runs.
- <a id="ControlsLock.run_named"></a>`run_named`: `str | None` -- What holds the run surface -- a run, a diagnostic, a home, or a finished run's files still writing -- as a sentence a person reads; None while nothing does. A display that pauses for that work reads this, so it keeps showing the scope under an idle control session.

<a id="ControlsLock.controls_locked"></a>
### `ControlsLock.controls_locked`

```python
controls_locked: bool  # property
```

Marks: reads (changes nothing).  
Raises nothing.

True while the whole control surface locks: the run surface is held, or a recording is live.

<a id="ControlsLock.named"></a>
### `ControlsLock.named`

```python
named: str | None  # property
```

Marks: reads (changes nothing).  
Raises nothing.

The sentence for what locks the controls now, None while nothing does.

The control session's while one is held, the holder's own run
included; else what holds the run surface; else a live recording.

<a id="ControlsLock.run_lockout"></a>
### `ControlsLock.run_lockout`

```python
run_lockout: bool  # property
```

Marks: reads (changes nothing).  
Raises nothing.

True while something holds the run surface: `run_named` or `control_named`.

A finished run's files hold it until the last one is written,
though the run has freed its claim: the controls stay locked until
the queue empties.

<a id="Credit"></a>
## `lumascope.Credit`

A record ([`to_dict()`](#to_dict)).  
Held in: [`Change.credits`](#Change.credits).

One frame counted toward a change, and who counted it.

**Fields**

- <a id="Credit.by"></a>`by`: `Counter` -- Who counted it: the capture's drain, a grab, or its delivery.
- <a id="Credit.seq"></a>`seq`: `int` -- The frame's arrival ordinal, from the grab that produced it.

<a id="DegradedOutput"></a>
## `lumascope.DegradedOutput`

A record ([`to_dict()`](#to_dict)).  
Held in: [`BuildResult.degraded_outputs`](#BuildResult.degraded_outputs).

A file a build made by its fallback algorithm, and why.

**Fields**

- <a id="DegradedOutput.algorithm"></a>`algorithm`: `StitchAlgorithm` -- The algorithm that made it.
- <a id="DegradedOutput.fallback_from"></a>`fallback_from`: `StitchAlgorithm` -- The algorithm it fell back from.
- <a id="DegradedOutput.fallback_message"></a>`fallback_message`: `str` -- Why the first could not make it.
- <a id="DegradedOutput.path"></a>`path`: `pathlib.Path` -- The file.

<a id="DeliveredRate"></a>
## `lumascope.DeliveredRate`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ImagingAPI.delivered_rate`](#ImagingAPI.delivered_rate).

What the camera delivered to the host over the last second.

`bytes_per_s / frame_rate_fps` is the bytes one frame takes on the link.
Both are 0 when nothing was delivered in the last window: no camera, a
camera not streaming, or no recent window measured.

**Fields**

- <a id="DeliveredRate.bytes_per_s"></a>`bytes_per_s`: `float` -- The bytes per second those same frames took on the link: the payload the camera sent, not the transport's protocol overhead.
- <a id="DeliveredRate.frame_rate_fps"></a>`frame_rate_fps`: `float` -- The frames stored per second, whatever any display does with them.

<a id="DisconnectFailure"></a>
## `lumascope.DisconnectFailure`

A record ([`to_dict()`](#to_dict)).  
Held in: [`ScopeDisconnectError.failures`](#ScopeDisconnectError.failures).

One step of a board's teardown that did not complete.

The LEDs' off is the LED controller's step and the motor STOP the motor
controller's; every board has its own disconnect. A board can fail
more than one step: an LED controller whose off and disconnect both
raised is two failures.

**Raises**

- `TypeError`: a step the board does not take.

**Fields**

- <a id="DisconnectFailure.board"></a>`board`: `Board` -- The board.
- <a id="DisconnectFailure.reason"></a>`reason`: `str | None = None` -- The failed step's reason; None for an error that carries none.
- <a id="DisconnectFailure.step"></a>`step`: `DisconnectStep` -- What failed on it.

<a id="DrawingGpu"></a>
## `lumascope.DrawingGpu`

A record ([`to_dict()`](#to_dict)).  
Held in: [`HostReading.drawing_gpu`](#HostReading.drawing_gpu).  
Taken by: [`ScopeSession.create`](#ScopeSession.create).

The GPU LumaViewPro's window draws on, as its OpenGL context names it.

Handed to `ScopeSession.create` by the host that draws; a host with
no window hands none.

**Fields**

- <a id="DrawingGpu.renderer"></a>`renderer`: `str` -- The context's `GL_RENDERER`, such as `Intel(R) HD Graphics 530`.
- <a id="DrawingGpu.vendor"></a>`vendor`: `str` -- The context's `GL_VENDOR`, such as `Intel` or `NVIDIA Corporation`.

<a id="EnhanceResult"></a>
## `lumascope.EnhanceResult`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingAPI.enhance`](#PostProcessingAPI.enhance), [`PostProcessingAPI.start_enhance`](#PostProcessingAPI.start_enhance).

What `enhance` made.

**Fields**

- <a id="EnhanceResult.created"></a>`created`: `tuple[EnhancedFile, ...]` -- Each derived file, with its source and recipe.
- <a id="EnhanceResult.message"></a>`message`: `str` -- The outcome in words.
- <a id="EnhanceResult.output_folder"></a>`output_folder`: `pathlib.Path` -- The folder the derived files are in.

<a id="EnhancedFile"></a>
## `lumascope.EnhancedFile`

A record ([`to_dict()`](#to_dict)).  
Held in: [`EnhanceResult.created`](#EnhanceResult.created).

One file Quick Enhance derived: its source, the derived image, and its recipe.

**Fields**

- <a id="EnhancedFile.output_path"></a>`output_path`: `pathlib.Path` -- The enhanced image, beside its source, in its source's format (`<name>_enhanced.tiff` or `<name>_enhanced.ome.tiff`).
- <a id="EnhancedFile.recipe_path"></a>`recipe_path`: `pathlib.Path` -- The JSON file beside it recording the settings the enhance applied (`<name>_enhanced.recipe.json`).
- <a id="EnhancedFile.source_path"></a>`source_path`: `pathlib.Path` -- The image the enhance was made from.

<a id="ExcludedInput"></a>
## `lumascope.ExcludedInput`

A record ([`to_dict()`](#to_dict)).  
Held in: [`BuildResult.excluded_inputs`](#BuildResult.excluded_inputs), [`PostProcessingFailedError.excluded_inputs`](#PostProcessingFailedError.excluded_inputs).

Files of one kind a post-processing build found in the folder and did not take.

A build's own earlier outputs are not among them: those it has already
made.

**Fields**

- <a id="ExcludedInput.count"></a>`count`: `int` -- How many.
- <a id="ExcludedInput.kind"></a>`kind`: `PostProcessingOperation` -- The build that made the files: `COMPOSITE`, `STITCH`, `Z_PROJECTION`, `VIDEO` or `HYPERSTACK`. A recording's frames, which only a video or a hyperstack takes, are never among them.

<a id="FailedCapture"></a>
## `lumascope.FailedCapture`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CaptureTally.failed`](#CaptureTally.failed).

One capture a run was asked for that produced no image.

**Fields**

- <a id="FailedCapture.message"></a>`message`: `str` -- Why no image came, in the words the log records.
- <a id="FailedCapture.scan_index"></a>`scan_index`: `int` -- The scan it belonged to, counting from 0.
- <a id="FailedCapture.step_index"></a>`step_index`: `int` -- The step's row in the protocol, counting from 0.
- <a id="FailedCapture.step_name"></a>`step_name`: `str` -- The step's name, as the protocol has it.

<a id="FieldOfView"></a>
## `lumascope.FieldOfView`

A record ([`to_dict()`](#to_dict)).  
Held in: [`OpticsStatus.field_of_view`](#OpticsStatus.field_of_view).

The area a frame covers on the sample, in micrometers.

**Fields**

- <a id="FieldOfView.height_um"></a>`height_um`: `float` -- The height of the sample the frame covers, in micrometers.
- <a id="FieldOfView.width_um"></a>`width_um`: `float` -- The width of the sample the frame covers, in micrometers.

<a id="FilesWritten"></a>
## `lumascope.FilesWritten`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`RunEvents.files_written`](#RunEvents.files_written).

A `files_written` event, sent once the run's last image write has landed.

**Fields**

- <a id="FilesWritten.outcome"></a>`outcome`: `FilesOutcome` -- `WRITTEN`, or `INCOMPLETE` when some of the run's images are not on disk: the run's files' outcome, as `RunFiles.outcome` names it.
- <a id="FilesWritten.run_dir"></a>`run_dir`: `pathlib.Path | None` -- The run's folder; None for a run that saved nothing.

<a id="FilterBounds"></a>
## `lumascope.FilterBounds`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CellCountFilters.area_um2`](#CellCountFilters.area_um2), [`CellCountFilters.intensity_max_pct`](#CellCountFilters.intensity_max_pct), [`CellCountFilters.intensity_mean_pct`](#CellCountFilters.intensity_mean_pct), [`CellCountFilters.intensity_min_pct`](#CellCountFilters.intensity_min_pct), [`CellCountFilters.perimeter_um`](#CellCountFilters.perimeter_um), [`CellCountFilters.sphericity`](#CellCountFilters.sphericity).

One filter's bounds: a region outside them is not counted.

**Fields**

- <a id="FilterBounds.max"></a>`max`: `float | None = None` -- The highest value kept; None is no upper bound.
- <a id="FilterBounds.min"></a>`min`: `float | None = None` -- The lowest value kept; None is no lower bound.

<a id="FocusFailure"></a>
## `lumascope.FocusFailure`

A record ([`to_dict()`](#to_dict)).  
Held in: [`RunOutcome.focus_failures`](#RunOutcome.focus_failures).

One step whose autofocus did not focus; the run went on at its fallback Z.

**Fields**

- <a id="FocusFailure.count"></a>`count`: `int` -- In how many scans it did not focus.
- <a id="FocusFailure.first_scan_index"></a>`first_scan_index`: `int` -- The first scan it did not focus in, counting from 0.
- <a id="FocusFailure.message"></a>`message`: `str` -- Why it did not focus in that scan, in the autofocus failure's words.
- <a id="FocusFailure.step_index"></a>`step_index`: `int` -- The step's row in the protocol, counting from 0.
- <a id="FocusFailure.step_name"></a>`step_name`: `str` -- The step's name, as the protocol has it.

<a id="Frame"></a>
## `lumascope.Frame`

In-process only: `image` has no wire form.  
Held in: [`FrameDelivered.frame`](#FrameDelivered.frame).  
Taken by: [`ImagingAPI.judge_frame`](#ImagingAPI.judge_frame), [`SimulationAPI.exposed_under`](#SimulationAPI.exposed_under).  
Handed to a callback of: [`ImagingAPI.add_frame_listener`](#ImagingAPI.add_frame_listener), [`ImagingAPI.remove_frame_listener`](#ImagingAPI.remove_frame_listener), [`LiveProcessingRegistry.register`](#LiveProcessingRegistry.register).

One delivered frame and the facts known when it was stored.

The camera's frame store builds it once, as the frame arrives, and every
reader -- a grab, a capture, the preview, each frame listener --
holds that one record, so the pixels, the arrival number, the depth and
the chunks it carries are always the same frame's. Read-only throughout:
the pixels refuse a write and the chunks are a read-only mapping. Two
records are equal only when they are the same delivery (identity).

**Fields**

- <a id="Frame.arrived_ns"></a>`arrived_ns`: `int` -- The scope's steady clock (`ScopeSession.host_steady_ns`) at the hand-over, where the driver first had the frame: a steady time to set against when a change was made.
- <a id="Frame.chunks"></a>`chunks`: `Mapping[str, int | float] | None` -- The camera's per-frame metadata (`ExposureTime`, `Gain`, `FrameID`, `Timestamp` on a Basler), or None for a camera that stamps none (IDS, FX2).
- <a id="Frame.image"></a>`image`: `ndarray` -- The pixels, cropped to the camera's window, read-only.
- <a id="Frame.seq"></a>`seq`: `int` -- Hand-over ordinal: how many frames this camera's handler had been handed when the driver first had this one. Only goes up, whatever the clocks do, and may skip a number for a frame handed over and never stored.
- <a id="Frame.significant_bits"></a>`significant_bits`: `int` -- Payload depth of these pixels (12 for Mono12 in a uint16 container), from the frame's own format.
- <a id="Frame.stored"></a>`stored`: `int` -- How many frames this camera's handler had stored, this one included. The frames stored between two records are the difference less one; the hand-over numbers overstate it by every frame never stored.
- <a id="Frame.wall_ns"></a>`wall_ns`: `int` -- The host's wall clock (`time.time_ns()`) at the hand-over, the arrival a saved file states. It can step backwards; order by `seq`.

<a id="FrameCaptured"></a>
## `lumascope.FrameCaptured`

In-process only: `image` has no wire form.  
Delivered by: [`RunEvents.frame_captured`](#RunEvents.frame_captured).

A `frame_captured` event, sent for each frame whose write the run's writer has taken.

**Fields**

- <a id="FrameCaptured.channel"></a>`channel`: `str` -- The key name of the channel the frame was taken for, the step's.
- <a id="FrameCaptured.frame_significant_bits"></a>`frame_significant_bits`: `int` -- The depth each summed frame was delivered at; with `frames_summed` it gives the sum's depth and full scale.
- <a id="FrameCaptured.frames_summed"></a>`frames_summed`: `int` -- How many frames are summed into `image`; 1 for a single frame.
- <a id="FrameCaptured.image"></a>`image`: `np.ndarray` -- The frame as its file gets it, a sum when summing; read-only.

<a id="FrameDelivered"></a>
## `lumascope.FrameDelivered`

In-process only: `Frame.image` has no wire form.  
Delivered by: [`ImagingAPI.add_frame_listener`](#ImagingAPI.add_frame_listener).

A frame the camera delivered.

**Fields**

- <a id="FrameDelivered.frame"></a>`frame`: `Frame` -- The frame's `Frame` record: the read-only image, its arrival number and times, its depth, and its chunk data when the camera sends any.

<a id="FrameRecord"></a>
## `lumascope.FrameRecord`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CapturedStill.record`](#CapturedStill.record), [`SavedStill.record`](#SavedStill.record).

The instrument's own account of one captured frame.

A field the instrument did not report is None. A still's record and a
recorded frame's are built the same way.

**Fields**

- <a id="FrameRecord.auto_gain"></a>`auto_gain`: `AutoGainConvergence | None` -- Where the standing auto-gain arm landed when the capture locked it (`AutoGainConvergence`); None when no arm stood. The lock's exposure and gain are `exposure_ms` and `gain_db`.
- <a id="FrameRecord.binning_size"></a>`binning_size`: `int` -- Binning the frame was delivered at.
- <a id="FrameRecord.black_level"></a>`black_level`: `float | None` -- The camera's black level parameter the frame was taken at, in the camera's own units (`CameraAPI.read_black_level`). None for a recorded frame: no frame reports it.
- <a id="FrameRecord.camera_model"></a>`camera_model`: `str | None` -- The camera that took it.
- <a id="FrameRecord.camera_timestamp_tick_hz"></a>`camera_timestamp_tick_hz`: `int | None` -- Ticks per second of that clock (`ScopeCapabilities.camera_timestamp_tick_hz`).
- <a id="FrameRecord.camera_timestamp_ticks"></a>`camera_timestamp_ticks`: `int | None` -- The camera's own clock for the frame (for a summed capture, the first frame's).
- <a id="FrameRecord.captured_at"></a>`captured_at`: `FrameTime` -- When the frame was taken, with what that time is (`FrameTime`).
- <a id="FrameRecord.clock_mapping"></a>`clock_mapping`: `ClockMapping | None` -- The camera's clock mapped onto the host's, latched by the capture at the top of the cycle that grabbed the frame, before its drain (`ClockMapping`); None on a camera without a latch (`capabilities.camera_has_clock_latch`), and when the latch probe failed as the camera came up.
- <a id="FrameRecord.dark"></a>`dark`: `bool | None` -- True when the frame was kept with no pixel above the dark floor while illumination was commanded on, after the capture waited out its budget for a lit one; for a summed capture, when any frame was. None when the capture did not judge it (no LED on, or `accept_dark`).
- <a id="FrameRecord.exposure_ms"></a>`exposure_ms`: `float | None` -- Per-frame exposure. For a summed capture this is each frame's exposure, not the total; `frames_summed` says how many. None for a recorded frame that carries no exposure of its own.
- <a id="FrameRecord.exposure_source"></a>`exposure_source`: `SettingSource | None` -- Whether `exposure_ms` is the frame's own or the setting read beside the grab (`SettingSource`); None exactly when `exposure_ms` is.
- <a id="FrameRecord.frame_id"></a>`frame_id`: `int | None` -- The camera's frame counter for the frame.
- <a id="FrameRecord.frame_significant_bits"></a>`frame_significant_bits`: `int` -- The depth each summed frame was delivered at (the driver's per-frame stamp). With `frames_summed` it is what the sum's tag, its rendering and its saturation are worked out from.
- <a id="FrameRecord.frames_summed"></a>`frames_summed`: `int` -- Number of frames summed into the image.
- <a id="FrameRecord.gain_db"></a>`gain_db`: `float | None` -- Gain the frame was taken at; None as `exposure_ms` is.
- <a id="FrameRecord.gain_source"></a>`gain_source`: `SettingSource | None` -- Whether `gain_db` is the frame's own or the setting read beside the grab; None exactly when `gain_db` is.
- <a id="FrameRecord.held_channel"></a>`held_channel`: `str | None` -- The channel whose stored settings the camera held for the grab; None when it held no channel's, after a raw camera write or with the settings a run's step wrote. The frame's own exposure and gain are the fields above either way.
- <a id="FrameRecord.illumination_by_address_ma"></a>`illumination_by_address_ma`: `Mapping[int, float]` -- Drive current of each LED address lit for the frame, by address. An address that was off is absent.
- <a id="FrameRecord.illumination_timing"></a>`illumination_timing`: `LightTiming` -- When those currents were read (`LightTiming`).
- <a id="FrameRecord.judgments"></a>`judgments`: `tuple[Judgment, ...] | None` -- The frame judged against each source's last change, as `ImagingAPI.judge_frame` judges one: for a summed capture, the first frame summed. Empty when no change has been recorded; None for a recorded frame, which is never judged.
- <a id="FrameRecord.saturated_fraction"></a>`saturated_fraction`: `float | None` -- The fraction of the frame's pixels at or near full scale, measured when the capture asked for the check (`all_ones_check`); for a summed capture, its most saturated frame. None when it did not ask.

<a id="FrameRule"></a>
## `lumascope.FrameRule`

A record ([`to_dict()`](#to_dict)).  
Held in: [`Change.rule`](#Change.rule), [`ScopeCapabilities.frame_rules`](#ScopeCapabilities.frame_rules).

The frames a source's changes wait, and where the count came from.

**Raises**

- `ValueError`: a count that is not a whole number, 0 or more.

**Fields**

- <a id="FrameRule.provenance"></a>`provenance`: `Mapping[str, str] | None` -- The run that measured the count, naming the microscope it was measured on; None for a shipped count.
- <a id="FrameRule.skip"></a>`skip`: `int` -- The frames a change of the source needs counted after it, before the first that counts: the most this camera's measured timing record shows for the source, over its directions and the microscopes it was measured on, a move taking the most over every move; else the shipped count.

<a id="FrameSize"></a>
## `lumascope.FrameSize`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`CameraAPI.frame_at_binning`](#CameraAPI.frame_at_binning), [`CameraAPI.frame_size`](#CameraAPI.frame_size), [`CameraAPI.pixel_alignment`](#CameraAPI.pixel_alignment), [`CameraAPI.read_frame_size`](#CameraAPI.read_frame_size), [`CameraAPI.set_binning`](#CameraAPI.set_binning), [`CameraAPI.set_frame_size`](#CameraAPI.set_frame_size).  
Held in: [`CameraLimits.frame_max`](#CameraLimits.frame_max), [`CameraLimits.frame_min`](#CameraLimits.frame_min), [`ScopeModel.max_frame`](#ScopeModel.max_frame).

A frame's size, in pixels.

**Fields**

- <a id="FrameSize.height"></a>`height`: `int` -- The frame's height, in pixels.
- <a id="FrameSize.width"></a>`width`: `int` -- The frame's width, in pixels.

<a id="FrameTime"></a>
## `lumascope.FrameTime`

A record ([`to_dict()`](#to_dict)).  
Held in: [`FrameRecord.captured_at`](#FrameRecord.captured_at).

When a frame was taken, with what that time is.

One value, so a time is never stated without its source: two clocks
give a frame its time, and a reader comparing frames must know which.

**Raises**

- `ValueError`: `at` states no offset. A time without one names no instant in the hour a clock change repeats, and cannot be compared with one that states one.

**Fields**

- <a id="FrameTime.at"></a>`at`: `datetime` -- The frame's time, host local with its UTC offset.
- <a id="FrameTime.source"></a>`source`: `TimestampSource` -- What `at` is (`TimestampSource`).

<a id="GpuAdapter"></a>
## `lumascope.GpuAdapter`

A record ([`to_dict()`](#to_dict)).  
Held in: [`HostReading.gpus`](#HostReading.gpus).

One of this PC's GPUs, as Windows lists it.

**Fields**

- <a id="GpuAdapter.description"></a>`description`: `str` -- Windows' name for it, such as `NVIDIA GeForce GTX 970M`.
- <a id="GpuAdapter.hybrid"></a>`hybrid`: `GpuHybridType` -- How Windows types it beside the PC's other GPUs (`GpuHybridType`): integrated, discrete, neither, both, or unread when Windows did not answer.
- <a id="GpuAdapter.vendor_id"></a>`vendor_id`: `int` -- Its maker's PCI vendor id: 0x8086 Intel, 0x10DE NVIDIA, 0x1002 AMD.

<a id="GraphOptions"></a>
## `lumascope.GraphOptions`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingAPI.graph_options`](#PostProcessingAPI.graph_options).

What a graph of a results table can be drawn with.

**Fields**

- <a id="GraphOptions.trendlines"></a>`trendlines`: `tuple[Trendline, ...]` -- The trendline kinds the axes given take: every kind until an axis rules some out (a time X takes no Power or Logarithmic).
- <a id="GraphOptions.x_axes"></a>`x_axes`: `tuple[str, ...]` -- The columns that can be the X axis: numbers and times.
- <a id="GraphOptions.y_axes"></a>`y_axes`: `tuple[str, ...]` -- The columns that can be the Y axis: numbers.

<a id="GraphResult"></a>
## `lumascope.GraphResult`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingAPI.graph`](#PostProcessingAPI.graph).

What a graph save wrote.

**Fields**

- <a id="GraphResult.message"></a>`message`: `str` -- The outcome in words.
- <a id="GraphResult.path"></a>`path`: `pathlib.Path` -- The PNG it wrote.

<a id="HeldClaim"></a>
## `lumascope.HeldClaim`

Returned by: [`ScopeSession.diagnostic_claim`](#ScopeSession.diagnostic_claim).  
Taken by: [`ProtocolRunner.run_autofocus`](#ProtocolRunner.run_autofocus), [`ProtocolRunner.start_autofocus`](#ProtocolRunner.start_autofocus).

The claim `ScopeSession.diagnostic_claim` yields, released when its `with` block ends.

Pass it as `claim=` to a run started inside the block
(`ProtocolRunner.start_autofocus`). A fresh object per taking: the
next one is a different object even when its holder description is
equal. A refusal's `holder` describes the holder; it does not return
this.

| Member | Summary |
|---|---|
| [`holds`](#HeldClaim.holds) | Whether this taking still holds the claim. |

<a id="HeldClaim.holds"></a>
### `HeldClaim.holds`

```python
holds: bool  # property
```

Marks: reads (changes nothing).  
Raises nothing.

Whether this taking still holds the claim.

False once it is released, and stays False: a later taking of the
same claim is a different object.

<a id="HostReading"></a>
## `lumascope.HostReading`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.host_reading`](#ScopeSession.host_reading).  
Held in: [`Status.host_reading`](#Status.host_reading).

This PC's resources, read once over the session's startup.

The window opens when the session is created and closes when its
startup motion ends: after homing, or at once on a host that does not
home.

**Fields**

- <a id="HostReading.cpu_pct"></a>`cpu_pct`: `float | None` -- The whole machine's CPU busy over the window, LumaViewPro's own startup included; None when no CPU time passed.
- <a id="HostReading.disk_free_bytes"></a>`disk_free_bytes`: `int | None` -- Its drive's free space at the window's end; None when the folder did not exist or could not be read.
- <a id="HostReading.drawing_gpu"></a>`drawing_gpu`: `DrawingGpu | None` -- The GPU LumaViewPro's window draws on; None when nothing draws (no window: the REST server, a script).
- <a id="HostReading.gpus"></a>`gpus`: `tuple[GpuAdapter, ...] | None` -- This PC's GPUs, each typed (`GpuAdapter.hybrid`), in the order Windows offers them to LumaViewPro, its own Graphics setting's choice first; None off Windows, or on a Windows that cannot list them so (before Windows 10 1803).
- <a id="HostReading.live_folder"></a>`live_folder`: `str` -- The live folder whose drive was read.
- <a id="HostReading.programs"></a>`programs`: `tuple[ProgramCpu, ...]` -- The other programs with the largest shares of the CPU over the window, up to three, largest first. LumaViewPro is not one; a process the OS would not let LumaViewPro read is not either.
- <a id="HostReading.ram_available_bytes"></a>`ram_available_bytes`: `int` -- The memory available at the window's end.
- <a id="HostReading.unread_processes"></a>`unread_processes`: `int` -- How many processes the OS would not let LumaViewPro read.
- <a id="HostReading.window_s"></a>`window_s`: `float` -- The window's length.

<a id="ImageStatistics"></a>
## `lumascope.ImageStatistics`

A record ([`to_dict()`](#to_dict)).  
Held in: [`SavedStill.statistics`](#SavedStill.statistics).

What an image's pixel values are, in its own counts.

Over every sample of the array, each color channel's included, at the
depth it holds: a 12-bit frame's counts run to 4095, a sum's to what it
reached. Saturation and darkness are the frame record's, measured
against the frame's full scale by the capture.

**Fields**

- <a id="ImageStatistics.maximum"></a>`maximum`: `int` -- The highest value.
- <a id="ImageStatistics.mean"></a>`mean`: `float` -- The mean value.
- <a id="ImageStatistics.median"></a>`median`: `int` -- The lowest value that at least half of the samples are at or below.
- <a id="ImageStatistics.minimum"></a>`minimum`: `int` -- The lowest value.
- <a id="ImageStatistics.percentile_1"></a>`percentile_1`: `int` -- The lowest value that at least 1% of the samples are at or below.
- <a id="ImageStatistics.percentile_99"></a>`percentile_99`: `int` -- The lowest value that at least 99% of the samples are at or below.
- <a id="ImageStatistics.standard_deviation"></a>`standard_deviation`: `float` -- The population standard deviation.

<a id="InjectedFault"></a>
## `lumascope.InjectedFault`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`SimulationAPI.injected`](#SimulationAPI.injected).

One fault injected on a simulated scope, as it was asked for.

**Fields**

- <a id="InjectedFault.arguments"></a>`arguments`: `dict[str, str | int | float | bool | None]` -- The arguments it was called with, by name.
- <a id="InjectedFault.member"></a>`member`: `str` -- The `scope.simulation` member that injected it.

<a id="Judgment"></a>
## `lumascope.Judgment`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ImagingAPI.judge_frame`](#ImagingAPI.judge_frame).  
Held in: [`FrameRecord.judgments`](#FrameRecord.judgments).

Whether one frame counts for one change, and the facts that decided it.

**Fields**

- <a id="Judgment.after_in_force_ms"></a>`after_in_force_ms`: `float | None` -- Milliseconds from the change's in-force time to the frame's arrival; None when it has none.
- <a id="Judgment.after_write_ms"></a>`after_write_ms`: `float` -- Milliseconds from the change's recording to the frame's arrival.
- <a id="Judgment.change"></a>`change`: `Change` -- The change judged against, as it stood when judged.
- <a id="Judgment.counts"></a>`counts`: `bool` -- The frame arrived after the change, the change was met before it (its count by frames before it, or its end), and an axis the change waits on had settled before it arrived.
- <a id="Judgment.frame_seq"></a>`frame_seq`: `int` -- The frame's hand-over ordinal.
- <a id="Judgment.frames_after"></a>`frames_after`: `int` -- Frames handed over after the change was recorded, up to and including this one: an upper bound on the frames stored after it, since a frame handed over may be dropped before the store.

<a id="Labware"></a>
## `lumascope.Labware`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`Lumascope.all_labware`](#Lumascope.all_labware), [`Lumascope.labware`](#Lumascope.labware).

One multi-well plate of the installation's catalog, read once at bring-up.

Plate positions are in mm from the plate's top-left corner.

| Member | Summary |
|---|---|
| [`well_index`](#Labware.well_index) | The (column, row) of the well center nearest a plate position, each counted from 0. |
| [`well_position`](#Labware.well_position) | The center of the well in column `i` and row `j`, in mm from the plate's top-left. |
| [`well_size_mm`](#Labware.well_size_mm) | A well's width and height in mm. |

**Fields**

- <a id="Labware.columns"></a>`columns`: `int` -- The number of columns of wells; 0 for a plate with no wells (the Blank labware).
- <a id="Labware.height_mm"></a>`height_mm`: `float` -- The plate's outline along Y, in mm.
- <a id="Labware.id"></a>`id`: `str` -- The plate's catalog key.
- <a id="Labware.offset_x_mm"></a>`offset_x_mm`: `float` -- The X of the first well's center, in mm.
- <a id="Labware.offset_y_mm"></a>`offset_y_mm`: `float` -- The Y of the first well's center, in mm.
- <a id="Labware.rows"></a>`rows`: `int` -- The number of rows of wells; 0 for a plate with no wells (the Blank labware).
- <a id="Labware.spacing_x_mm"></a>`spacing_x_mm`: `float` -- The pitch between well centers along X, in mm.
- <a id="Labware.spacing_y_mm"></a>`spacing_y_mm`: `float` -- The pitch between well centers along Y, in mm.
- <a id="Labware.standard"></a>`standard`: `str` -- The plate standard the catalog says the plate follows (`ANSI SLAS 2004`); '' where it states none.
- <a id="Labware.well_diameter_mm"></a>`well_diameter_mm`: `float | None` -- A well's diameter, in mm; None where the catalog states none.
- <a id="Labware.width_mm"></a>`width_mm`: `float` -- The plate's outline along X, in mm.

<a id="Labware.well_index"></a>
### `Labware.well_index`

```python
def well_index(self, x_mm: float, y_mm: float) -> tuple[int, int] | None
```

Marks: in-process; reads (changes nothing).

The (column, row) of the well center nearest a plate position, each counted from 0.

None when that center is outside the grid: the position is more
than half a pitch beyond the outer well centers, off the plate's
wells, or the plate has no wells at all (the Blank labware).
Within the grid a position names its nearest well whether or not
it is inside it: the well is judged by the spacing, never the
diameter.

**Args**

- `x_mm`: The plate X, in mm from the plate's left edge.
- `y_mm`: The plate Y, in mm from the plate's top edge.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'`, `x_mm` or `y_mm` is not a finite number, which names no well.

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`

<a id="Labware.well_position"></a>
### `Labware.well_position`

```python
def well_position(self, i: int, j: int) -> tuple[float, float]
```

Marks: in-process; reads (changes nothing).

The center of the well in column `i` and row `j`, in mm from the plate's top-left.

**Args**

- `i`: The well's column, counted from 0 at the left.
- `j`: The well's row, counted from 0 at the top.

**Raises**

- `ArgumentRefusedError`: `'well_unknown'`, `i` is not a column or `j` not a row of this plate (every index on a plate with no wells, the Blank labware): a center computed past the grid is a place no well is.

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `well_unknown`

<a id="Labware.well_size_mm"></a>
### `Labware.well_size_mm`

```python
well_size_mm: tuple[float, float]  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

A well's width and height in mm.

Its diameter both ways, or, where the catalog states none, its
spacing on each axis, so each well fills its place in the grid.

<a id="LedBoardInfo"></a>
## `lumascope.LedBoardInfo`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`DiagnosticsAPI.led_info`](#DiagnosticsAPI.led_info).

The LED board's firmware, as it reported it at connect.

Each field is None when it is unknown: no board, a board that did not
answer, or one with no firmware of its own (an FX2 scope's LED
peripheral).

**Fields**

- <a id="LedBoardInfo.command_set"></a>`command_set`: `LedCommandSet | None` -- `LedCommandSet.V2` (INFO, SELFTEST, I2CSCAN, LEDREAD), `LedCommandSet.LEGACY` (INFO only: firmware older than v2), or None: no text command channel, as on an FX2 scope, or no board.
- <a id="LedBoardInfo.firmware_date"></a>`firmware_date`: `str | None` -- As `MotorBoardInfo.firmware_date`.
- <a id="LedBoardInfo.firmware_version"></a>`firmware_version`: `str | None` -- As `MotorBoardInfo.firmware_version`.

<a id="LedReading"></a>
## `lumascope.LedReading`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`IlluminationAPI.led_states`](#IlluminationAPI.led_states).  
Taken by: [`IlluminationAPI.restore_led_state`](#IlluminationAPI.restore_led_state).  
Delivered by: [`IlluminationAPI.add_led_listener`](#IlluminationAPI.add_led_listener).

One LED address: the channel it lights, what it is doing, and its current.

The answer of every LED read and the `led` event.

**Fields**

- <a id="LedReading.address"></a>`address`: `int` -- The LED board address.
- <a id="LedReading.channel"></a>`channel`: `str | None` -- The channel the unit's identity names for the address, read at the moment of the reading; None when the identity names none, which never hides the address.
- <a id="LedReading.illumination_ma"></a>`illumination_ma`: `float | None` -- The commanded current in mA when lit; None otherwise.
- <a id="LedReading.state"></a>`state`: `LedState` -- Lit, dark, or unknown.

<a id="LeftOutImage"></a>
## `lumascope.LeftOutImage`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CellCountResult.left_out`](#CellCountResult.left_out).

An image in a counted folder the count left out, and why.

**Fields**

- <a id="LeftOutImage.path"></a>`path`: `pathlib.Path` -- The image, by its name in the folder.
- <a id="LeftOutImage.reason"></a>`reason`: `LeftOutReason` -- Why the count left it out.

<a id="LiveFolderEntry"></a>
## `lumascope.LiveFolderEntry`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.live_folder_listing`](#ScopeSession.live_folder_listing).

One file or folder in a live-folder listing.

**Fields**

- <a id="LiveFolderEntry.kind"></a>`kind`: `EntryKind` -- Whether it is a file or a folder.
- <a id="LiveFolderEntry.modified"></a>`modified`: `datetime` -- When it was last modified, in local time with its offset.
- <a id="LiveFolderEntry.name"></a>`name`: `str` -- Its full name under the live folder, `/`-separated on every host: what a path parameter, a download and a further listing take.
- <a id="LiveFolderEntry.size_bytes"></a>`size_bytes`: `int` -- Its size in bytes, as the file system reports it.

<a id="LiveProcessingRegistry"></a>
## `lumascope.LiveProcessingRegistry`

Held in: [`PluginRegistry.live_processing`](#PluginRegistry.live_processing).

Plugins that listen on every frame the camera delivers.

Each `register` adds the plugin's `frame_handler` as a frame
listener (`ImagingAPI.add_frame_listener`, whose time budget and
read-only frame it keeps), called on the camera's thread. The host
removes it when it unloads the plugin, or when the plugin's own
`register` raises.

| Member | Summary |
|---|---|
| [`register`](#LiveProcessingRegistry.register) | Add a listener on every frame the camera delivers. |

<a id="LiveProcessingRegistry.register"></a>
### `LiveProcessingRegistry.register`

```python
def register(self, spec: PluginSpec, frame_handler: Callable[[Frame], None]) -> None
```

Marks: in-process.

Add a listener on every frame the camera delivers.

**Args**

- `spec`: The plugin.
- `frame_handler`: Called `frame_handler(frame)` with each `Frame`, on the camera's thread (`ImagingAPI.add_frame_listener`).

**Raises**

- `PluginRegistrationError`: `'name_taken'`, the namespace already holds a plugin of that name.
- `HardwareCommandRefusedError`: `'not_connected'`, no camera is connected; nothing is registered.

**Outcomes**

- [`PluginRegistrationError`](#PluginRegistrationError): `name_taken`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`

<a id="LiveWork"></a>
## `lumascope.LiveWork`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.live_work`](#ScopeSession.live_work).  
Held in: [`Status.live_work`](#Status.live_work).

Everything a session is still doing, read once.

Each item is read from its owner as that owner answers, one after
another rather than under one lock, so two items can describe
slightly different moments; the close waits until a read finds none.

**Fields**

- <a id="LiveWork.lifecycle"></a>`lifecycle`: `SessionLifecycle` -- Where the session stands: `OPEN` while it takes work; `CLOSING` once its close has begun, when nothing new takes the scope and the close waits for this work; `CLOSED` once it has shut down.
- <a id="LiveWork.work"></a>`work`: `tuple[WorkItem, ...]` -- The work still under way, in the order the session asked: what holds the scope first, then what finishes after.

<a id="MissingPart"></a>
## `lumascope.MissingPart`

A record ([`to_dict()`](#to_dict)).  
Held in: [`HardwareCommandRefusedError.missing`](#HardwareCommandRefusedError.missing), [`ProtocolRunRefusedError.missing`](#ProtocolRunRefusedError.missing).

The part a refused command needed that the scope does not have.

The refusal's reason and its sentence are the part's (`Part`), so no
raise words its own: a board the model has is not connected, a motion
part -- the motors, a stage axis's motor, the turret, the XY stage --
is absent, and every other part -- a channel, a channel's LED, an LED
address, a feature a board lacks -- is not on this scope. A part that
is one of several says which beside it: a stage axis's motor its
`axis`, a channel and a channel's LED their `channel`, an LED board
address its `address`; every other part carries none.

**Raises**

- `TypeError`: a part given a qualifier it does not take, or not given the one it takes.

**Fields**

- <a id="MissingPart.address"></a>`address`: `int | None = None` -- The LED board address, as the command named it, for `Part.LED_ADDRESS`; None for every other part.
- <a id="MissingPart.axis"></a>`axis`: `StageAxis | None = None` -- The stage axis, for `Part.AXIS`; None for every other part.
- <a id="MissingPart.channel"></a>`channel`: `str | None = None` -- The channel, as the command named it, for `Part.CHANNEL` and `Part.CHANNEL_LED`; None for every other part.
- <a id="MissingPart.part"></a>`part`: `Part` -- The part.

<a id="MotorBoardInfo"></a>
## `lumascope.MotorBoardInfo`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`DiagnosticsAPI.motor_info`](#DiagnosticsAPI.motor_info).

The motor board's identity, as it reported it at connect.

Each field is None when it is unknown: no board, a board that did not
answer, or a reply that could not be read.

**Fields**

- <a id="MotorBoardInfo.command_set"></a>`command_set`: `MotorCommandSet | None` -- `MotorCommandSet.TEXT` for a board with a text command channel; None for one without (the TMCM-6110, which speaks binary datagrams) and for no board.
- <a id="MotorBoardInfo.firmware_date"></a>`firmware_date`: `str | None` -- The date INFO carried.
- <a id="MotorBoardInfo.firmware_version"></a>`firmware_version`: `str | None` -- The parsed version, or `'original'` for a board that answered INFO with no version string.
- <a id="MotorBoardInfo.model"></a>`model`: `str | None` -- The scope model the board itself reports (`'LS850T'`).
- <a id="MotorBoardInfo.serial_number"></a>`serial_number`: `str | None` -- The board's serial number.

<a id="NamespaceHealth"></a>
## `lumascope.NamespaceHealth`

A record ([`to_dict()`](#to_dict)).  
Held in: [`PluginHealth.namespaces`](#PluginHealth.namespaces).

One namespace's registered plugins and their failures, read once.

**Fields**

- <a id="NamespaceHealth.loaded"></a>`loaded`: `tuple[PluginStatus, ...]` -- The plugins registered in this namespace when the snapshot was taken.
- <a id="NamespaceHealth.namespace"></a>`namespace`: `str` -- The namespace this snapshot is of: `ui`, `post_processing`, `live_processing` or `rest`.
- <a id="NamespaceHealth.runtime_failures"></a>`runtime_failures`: `tuple[PluginRuntimeFailure, ...]` -- Every failure of a plugin handler in this namespace since it was created, raised or returned, oldest first; never trimmed.

<a id="Notification"></a>
## `lumascope.Notification`

A record ([`to_dict()`](#to_dict)).  
Handed to a callback of: [`ScopeSession.create`](#ScopeSession.create), [`ScopeSession.remove_outcome_listener`](#ScopeSession.remove_outcome_listener).  
Delivered by: [`ScopeSession.add_outcome_listener`](#ScopeSession.add_outcome_listener).

Immutable notification payload delivered to listeners.

Every listener receives every post, shown or not: `shown` is the
center's decision whether this one is for display now (shutdown, an
unattended run's mute, an attended run that already showed the same post,
and the dedup window say no), so a listener that
displays opens only the shown ones and a listener that records keeps
them all.

**Fields**

- <a id="Notification.category"></a>`category`: `str` -- The part of the instrument it is about, such as `'Motor'`, `'Camera'`, `'FileIO'` or `'Protocol'`.
- <a id="Notification.cause"></a>`cause`: `RefusalCause | None = None` -- Whether the same request could succeed later: the outcome type's cause for its reason, None where its type declares none (a fault among them), and None for a post made with no outcome behind it.
- <a id="Notification.fatal"></a>`fatal`: `bool = False` -- True for a fault that ended its operation: it reaches a person even while an unattended run mutes the others.
- <a id="Notification.kind"></a>`kind`: `OutcomeKind = OutcomeKind.UNCLASSIFIED` -- What the outcome is, read from its type; `UNCLASSIFIED` for a post made with no outcome behind it.
- <a id="Notification.message"></a>`message`: `str` -- The words a person reads.
- <a id="Notification.monotonic_s"></a>`monotonic_s`: `float = ...` -- When it was posted, on this process's monotonic clock, in seconds: the order of two notifications within one process.
- <a id="Notification.operation_key"></a>`operation_key`: `str = ''` -- The piece of work it is one of a sequence about, a starting notice and the notice that answers it, so a display can replace the earlier one; empty for a notification on its own.
- <a id="Notification.outcome_id"></a>`outcome_id`: `int = ...` -- The outcome's number: the same for both deliveries of one outcome (muted, then shown when a person asks for it), different for every other.
- <a id="Notification.reason"></a>`reason`: `str = ''` -- The outcome's machine-readable code, read from its type; empty for a post that declares none.
- <a id="Notification.remedy"></a>`remedy`: `Remedy | None = None` -- The action that answers the outcome, offered to a person; None when it has none.
- <a id="Notification.shown"></a>`shown`: `bool = True` -- Whether it is for display now; False when shutdown, an unattended run's mute, a run that already showed it, or the repeat window holds it back. The window never holds back a post a run tells once, such as its ending.
- <a id="Notification.solicited"></a>`solicited`: `bool = False` -- True when it answers a request just made, a refused press or call, so neither the unattended mute nor the repeat window holds it back.
- <a id="Notification.title"></a>`title`: `str` -- The short heading a person reads.
- <a id="Notification.wall_time_epoch_s"></a>`wall_time_epoch_s`: `float = ...` -- When it was posted, in seconds since the epoch, for a client in another process.

<a id="Objective"></a>
## `lumascope.Objective`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`Lumascope.all_objectives`](#Lumascope.all_objectives), [`Lumascope.objective`](#Lumascope.objective).

One objective of the installation's catalog, read once at bring-up.

**Fields**

- <a id="Objective.autofocus_half_range_um"></a>`autofocus_half_range_um`: `float` -- How far, in um, autofocus searches either side of where it starts.
- <a id="Objective.autofocus_step_max_um"></a>`autofocus_step_max_um`: `float` -- The Z step, in um, autofocus starts at.
- <a id="Objective.autofocus_step_min_um"></a>`autofocus_step_min_um`: `float` -- The Z step, in um, autofocus refines down to.
- <a id="Objective.depth_of_field_um"></a>`depth_of_field_um`: `float` -- The objective's depth of field, in um; only the simulated camera reads it, for how fast its focus falls off.
- <a id="Objective.description"></a>`description`: `str` -- The objective's full name, for a person to read (`'1.25x Plan Apochromat Olympus'`).
- <a id="Objective.focal_length_mm"></a>`focal_length_mm`: `float` -- The objective's focal length, in mm; with the tube lens's, it sets the size of an image's pixel.
- <a id="Objective.focus_peak_fwhm_dense_um"></a>`focus_peak_fwhm_dense_um`: `float | None = None` -- The objective's measured focus-peak width (full width at half maximum), in um; None until it has been measured.
- <a id="Objective.id"></a>`id`: `str` -- The catalog key, the objective's one identity everywhere in the program.
- <a id="Objective.jog_xy_coarse_um"></a>`jog_xy_coarse_um`: `float` -- The distance, in um, a coarse X or Y jog moves.
- <a id="Objective.jog_xy_fine_um"></a>`jog_xy_fine_um`: `float` -- The distance, in um, a fine X or Y jog moves.
- <a id="Objective.jog_z_coarse_um"></a>`jog_z_coarse_um`: `float` -- The distance, in um, a coarse Z jog moves.
- <a id="Objective.jog_z_fine_um"></a>`jog_z_fine_um`: `float` -- The distance, in um, a fine Z jog moves.
- <a id="Objective.magnification"></a>`magnification`: `float` -- The objective's nominal magnification (`10` for a 10x objective).
- <a id="Objective.manufacturer"></a>`manufacturer`: `str` -- Who makes the glass; the catalog lists each maker's objectives together (`Lumascope.all_objectives`).
- <a id="Objective.numerical_aperture"></a>`numerical_aperture`: `float` -- The objective's numerical aperture, written into a saved file's metadata.
- <a id="Objective.short_name"></a>`short_name`: `str` -- The token step and file names carry, derived from the id alone (`'10xOly'` for `'10x Oly'`).
- <a id="Objective.working_distance_mm"></a>`working_distance_mm`: `float` -- The objective's working distance, in mm, written into a saved file's metadata.

<a id="ObjectiveQuestion"></a>
## `lumascope.ObjectiveQuestion`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.current_slot_objective_question`](#ScopeSession.current_slot_objective_question), [`ScopeSession.objective_question`](#ScopeSession.objective_question).

Which objective is in the light path; what to ask the user.

Returned by `ScopeSession.objective_question` when no one has ever
confirmed the objective on this install, or the turret sits on a slot
with no assignment; and by `current_slot_objective_question` whenever
a person asks to say what the current turret slot holds, or on a scope
without a turret which objective is installed. The pixel size
derived from the objective is stamped into the scale bar and every
saved image's metadata, and a wrong scale cannot be told from a
measured one afterwards -- so the session exposes the question instead
of assuming silently, and a host renders it however it likes. The answer goes back through
`ScopeSession.confirm_objective`.

**Fields**

- <a id="ObjectiveQuestion.choices"></a>`choices`: `tuple[str, ...]` -- The catalog, in its shipped order.
- <a id="ObjectiveQuestion.proposed"></a>`proposed`: `str` -- The catalog id to offer as the default.
- <a id="ObjectiveQuestion.turret_slot"></a>`turret_slot`: `int | None` -- The slot the answer binds to, or None on a non-turret model.

<a id="Operation"></a>
## `lumascope.Operation`

Returned by: [`ManualCaptureController.start_save_still`](#ManualCaptureController.start_save_still), [`ManualRecordingController.start`](#ManualRecordingController.start), [`MotionAPI.start_center_on`](#MotionAPI.start_center_on), [`MotionAPI.start_home`](#MotionAPI.start_home), [`MotionAPI.start_jog`](#MotionAPI.start_jog), [`MotionAPI.start_move_to_plate`](#MotionAPI.start_move_to_plate), [`MotionAPI.start_move_to_plate_nearest`](#MotionAPI.start_move_to_plate_nearest), [`MotionAPI.start_move_to_well`](#MotionAPI.start_move_to_well), [`MotionAPI.start_move_turret`](#MotionAPI.start_move_turret), [`MotionAPI.start_move_xy`](#MotionAPI.start_move_xy), [`MotionAPI.start_move_xy_by`](#MotionAPI.start_move_xy_by), [`MotionAPI.start_move_z`](#MotionAPI.start_move_z), [`MotionAPI.start_move_z_by`](#MotionAPI.start_move_z_by), [`PostProcessingAPI.start_build`](#PostProcessingAPI.start_build), [`PostProcessingAPI.start_count_cells`](#PostProcessingAPI.start_count_cells), [`PostProcessingAPI.start_enhance`](#PostProcessingAPI.start_enhance), [`ProtocolRunner.start_autofocus`](#ProtocolRunner.start_autofocus), [`ProtocolRunner.start_autofocus_all_steps`](#ProtocolRunner.start_autofocus_all_steps), [`ProtocolRunner.start_composite`](#ProtocolRunner.start_composite), [`ProtocolRunner.start_protocol`](#ProtocolRunner.start_protocol), [`ProtocolRunner.start_single_scan`](#ProtocolRunner.start_single_scan), [`ProtocolRunner.start_zstack`](#ProtocolRunner.start_zstack), [`ScopeSession.last_run`](#ScopeSession.last_run), [`ScopeSession.start_application_session`](#ScopeSession.start_application_session), [`ScopeSession.start_go_to_bookmark`](#ScopeSession.start_go_to_bookmark), [`ScopeSession.start_go_to_channel_focus`](#ScopeSession.start_go_to_channel_focus), [`ScopeSession.start_go_to_step`](#ScopeSession.start_go_to_step), [`ScopeSession.start_make_logs_zip`](#ScopeSession.start_make_logs_zip), [`ScopeSession.start_make_support_report`](#ScopeSession.start_make_support_report), [`ScopeSession.start_select_objective`](#ScopeSession.start_select_objective), [`SimulationAPI.hold_axis`](#SimulationAPI.hold_axis).  
Taken by: [`ScopeSession.held_by_other`](#ScopeSession.held_by_other).

One operation in flight: its outcome, its done-callbacks, its stop and its progress.

`T` is what `result()` returns once it is done: each member that
starts one says it (`Operation[RunOutcome]` for a run,
`Operation[None]` for a move).

| Member | Summary |
|---|---|
| [`add_done_callback`](#Operation.add_done_callback) | Run `fn(self)` on the callback thread once this operation is done. |
| [`done`](#Operation.done) | Whether this operation is done: its outcome is set and every observer may read it. |
| [`exception`](#Operation.exception) | What the operation raised, waiting up to `timeout` for it; None when it ended with a result. |
| [`progress`](#Operation.progress) | Where this operation has got, read now; None for one that keeps no progress record. |
| [`result`](#Operation.result) | What the operation ended with, waiting up to `timeout` for it; the Future's `result`. |
| [`stop`](#Operation.stop) | Stop this operation's work; only asks, and the operation ends on its own. |

**Fields**

- <a id="Operation.files"></a>`files`: `Operation[RunFiles] | None` -- A run's files, as their own operation: done once the run's images are on disk or given up on, its hyperstack build (when it has one) has ended and its `files_written` has been delivered, with the run's `RunFiles`. None on every other operation.

<a id="Operation.add_done_callback"></a>
### `Operation.add_done_callback`

```python
def add_done_callback(self, fn: Callable[[Operation], object]) -> None
```

Marks: in-process.  
Raises nothing.

Run `fn(self)` on the callback thread once this operation is done.

Every operation's callbacks run on that one thread, one at a time in
the order their operations settled; a callback's raise is reported,
not raised to anyone.

**Args**

- `fn`: Called with this operation once it is done.

<a id="Operation.done"></a>
### `Operation.done`

```python
def done(self) -> bool
```

Marks: in-process.  
Raises nothing.

Whether this operation is done: its outcome is set and every observer may read it.

<a id="Operation.exception"></a>
### `Operation.exception`

```python
def exception(self, timeout: float | None = None) -> BaseException | None
```

Marks: in-process.

What the operation raised, waiting up to `timeout` for it; None when it ended with a result.

**Args**

- `timeout`: The longest wait for the operation to end, in seconds, 0 to 30 days; None waits for as long as it takes.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout` is not a wait from 0 to 30 days.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, this is the UI thread and the operation is not done.
- `OperationWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout` ran out with the operation still going; it goes on.

**Outcomes**

- [`OperationWaitExpiredError`](#OperationWaitExpiredError): `still_running`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`

<a id="Operation.progress"></a>
### `Operation.progress`

```python
def progress(self) -> RunProgress | None
```

Marks: reads (changes nothing).  
Raises nothing.

Where this operation has got, read now; None for one that keeps no progress record.

<a id="Operation.result"></a>
### `Operation.result`

```python
def result(self, timeout: float | None = None) -> T
```

Marks: in-process.

What the operation ended with, waiting up to `timeout` for it; the Future's `result`.

An operation that ended in a raise raises it here: what its starting
member's `Returns:` names.

**Args**

- `timeout`: The longest wait for the operation to end, in seconds, 0 to 30 days; None waits for as long as it takes.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout` is not a wait from 0 to 30 days.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, this is the UI thread and the operation is not done.
- `OperationWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout` ran out with the operation still going; it goes on.

**Outcomes**

- [`OperationWaitExpiredError`](#OperationWaitExpiredError): `still_running`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`

<a id="Operation.stop"></a>
### `Operation.stop`

```python
def stop(self) -> None
```

Stop this operation's work; only asks, and the operation ends on its own.

Does nothing once the operation is done, or once its work has ended
and it is still telling its listeners, or when it has no stop (a
still): a stop that arrives late never touches another operation.

**Raises**

- `HardwareCommandRefusedError`: a move's or a home's stop, which is `stop_motion`'s: `'not_connected'` or `'axis_absent'`, no motor controller; `'home_not_stoppable'`, a home drives on a board that cannot stop one. A run's and a recording's stop raise nothing.
- `MotorStopFailedError`: a move's or a home's STOP was not taken by the board, so the stage may still be moving.

**Outcomes**

- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `home_not_stoppable`, `axis_absent`, `not_connected`
- [`MotorStopFailedError`](#MotorStopFailedError): `motor_stop_failed`

<a id="OpticsStatus"></a>
## `lumascope.OpticsStatus`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`RuntimeState.optics_status`](#RuntimeState.optics_status).

The objective in the light path and the area the camera's frame covers, each its value or why it is unknown.

The state a display shows, read with no catch: an unknown is answered as
the refusal that says why, its reason and sentence, never raised and
never a bare None. One field per value, so a value and a refusal cannot
both be held.

**Fields**

- <a id="OpticsStatus.field_of_view"></a>`field_of_view`: `FieldOfView | ObjectiveUnknownError | HardwareCommandRefusedError | PixelSizeUnknownError` -- The frame's extent on the sample, or the first reason it is unknown, in this order: the objective's `ObjectiveUnknownError`; `HardwareCommandRefusedError`, `'not_connected'` naming the camera, or `'scope_disconnected'` after the scope's shutdown; `PixelSizeUnknownError`, `'optics_undeclared'`, `'binning_unread'` or `'frame_size_unread'`.
- <a id="OpticsStatus.objective"></a>`objective`: `str | ObjectiveUnknownError` -- The active objective's id, or `ObjectiveUnknownError`: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'` or `'none_selected'`.

<a id="Outcome"></a>
## `lumascope.Outcome`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`outcome_of`](#outcome_of).

What an exception's type says it is, read once for every host that answers it.

**Fields**

- <a id="Outcome.cause"></a>`cause`: `RefusalCause | None = None` -- Whether the same request could succeed later, as a refusal's, a quiet outcome's or a raised notice's type declares (`RefusalCause`); None for a fault, a notice that is only reported, and a by-contract cancel, which declares none.
- <a id="Outcome.fatal"></a>`fatal`: `bool` -- A fault that ends what was running.
- <a id="Outcome.for_person"></a>`for_person`: `bool` -- Whether `words` are written for the person: a refusal's, a notice's, a quiet outcome's, and a fault's whose type writes them so. Any other fault's are a developer's.
- <a id="Outcome.kind"></a>`kind`: `OutcomeKind` -- A refusal, a notice, a quiet outcome or a fault.
- <a id="Outcome.reason"></a>`reason`: `str` -- Its machine-readable code; empty when its type declares none.
- <a id="Outcome.remedy"></a>`remedy`: `Remedy | None` -- The one action that answers it, when it has one.
- <a id="Outcome.shown_words"></a>`shown_words`: `str` -- What a person reads, the words a REST problem's `detail` carries: `words` when written for one; else its type's one sentence of what failed and what to do; else, for an exception whose type says neither, LumaViewPro's own fault: that it hit an internal fault, and a request for a support report.
- <a id="Outcome.title"></a>`title`: `str | None` -- The heading its type declares; None for a fault whose type declares none, which each host names in its own way.
- <a id="Outcome.words"></a>`words`: `str` -- Its own words, or a sentence saying they could not be written.

<a id="PartStatus"></a>
## `lumascope.PartStatus`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`BringUpRecord.missing`](#BringUpRecord.missing).  
Held in: [`BringUpRecord.parts`](#BringUpRecord.parts).

One part of the scope at bring-up.

**Fields**

- <a id="PartStatus.detail"></a>`detail`: `str = ''` -- The driver's or the error's own words, for the log and the record, each problem's joined with "; "; empty when there are none.
- <a id="PartStatus.expected"></a>`expected`: `bool = True` -- Whether this scope's model has one. A manual scope has no motor board, so its absence is not a failure; until the model is known every part is expected.
- <a id="PartStatus.part"></a>`part`: `Board` -- Which board.
- <a id="PartStatus.reason"></a>`reason`: `PartReason | None = None` -- Why the part is not up, which a part that is not up always names; on a part that is up, a problem it met coming up, the one a person acts on first when it met several (`PartReason` lists them); None when nothing is wrong.
- <a id="PartStatus.remedy"></a>`remedy`: `Remedy | None = None` -- The action LumaViewPro can take for the part, the one the notice of its reason offered, taken through `ScopeSession.apply_remedy` by its `member`: Repair for a camera on `camera_driver_unusable` where this installation can run it. None when there is none.
- <a id="PartStatus.up"></a>`up`: `bool` -- Whether a real driver came up for it.

<a id="PlateLocation"></a>
## `lumascope.PlateLocation`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`MotionAPI.move_to_plate_nearest`](#MotionAPI.move_to_plate_nearest), [`MotionAPI.start_move_to_plate_nearest`](#MotionAPI.start_move_to_plate_nearest), [`RuntimeState.frame_point_plate`](#RuntimeState.frame_point_plate), [`RuntimeState.stage_to_plate`](#RuntimeState.stage_to_plate), [`ScopeSession.bookmark`](#ScopeSession.bookmark), [`ScopeSession.plate_position`](#ScopeSession.plate_position), [`ScopeSession.save_bookmark`](#ScopeSession.save_bookmark).  
Taken by: [`MotionAPI.move_to_plate`](#MotionAPI.move_to_plate), [`MotionAPI.move_to_plate_nearest`](#MotionAPI.move_to_plate_nearest), [`MotionAPI.start_move_to_plate`](#MotionAPI.start_move_to_plate), [`MotionAPI.start_move_to_plate_nearest`](#MotionAPI.start_move_to_plate_nearest), [`ProtocolRunner.run_single_scan`](#ProtocolRunner.run_single_scan), [`ProtocolRunner.start_single_scan`](#ProtocolRunner.start_single_scan), [`ScopeSession.add_step`](#ScopeSession.add_step).

A place on a plate, focus included: X and Y in mm on the plate, Z in um.

The one record of a plate position: what a conversion, a bookmark and
a move to the plate state, so what one answers another takes.

**Fields**

- <a id="PlateLocation.x_mm"></a>`x_mm`: `float | None` -- The X on the plate, in mm from its left edge; None for no position on X, which a move leaves where it is.
- <a id="PlateLocation.y_mm"></a>`y_mm`: `float | None` -- The Y on the plate, in mm from its top edge; None for no position on Y, which a move leaves where it is.
- <a id="PlateLocation.z_um"></a>`z_um`: `float | None` -- The focus position, in um; None for no position on Z, which a move leaves where it is.

<a id="PluginHealth"></a>
## `lumascope.PluginHealth`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.plugin_health`](#ScopeSession.plugin_health).

Every namespace's health and the plugins that did not load.

**Fields**

- <a id="PluginHealth.namespaces"></a>`namespaces`: `tuple[NamespaceHealth, ...]` -- One snapshot per namespace, in the order `ui`, `post_processing`, `live_processing`, `rest`.
- <a id="PluginHealth.not_loaded"></a>`not_loaded`: `tuple[PluginNotLoaded, ...]` -- Every plugin that did not load, in the order discovery met them.

<a id="PluginNotLoaded"></a>
## `lumascope.PluginNotLoaded`

A record ([`to_dict()`](#to_dict)).  
Held in: [`PluginHealth.not_loaded`](#PluginHealth.not_loaded).

A plugin that did not load, and why.

It has no namespace: a plugin is filed under one only by registering,
which a plugin that never loaded did not do.

**Fields**

- <a id="PluginNotLoaded.message"></a>`message`: `str` -- Why it did not load, in words a person can act on.
- <a id="PluginNotLoaded.name"></a>`name`: `str` -- The plugin's name, or its entry point's when it has no spec.
- <a id="PluginNotLoaded.version"></a>`version`: `str` -- The plugin's version, or '' when it is not known.

<a id="PluginRegistry"></a>
## `lumascope.PluginRegistry`

Returned by: [`ScopeSession.plugins`](#ScopeSession.plugins).

The namespaces a plugin registers in: the session's `plugins`.

`rest` is reserved and not published: a plugin cannot add REST routes
in this release, and a registration there is refused.

Built as `PluginRegistry(scope)`, with the scope whose camera the
live-processing listeners listen to. A plugin's own test builds one to
run its `register` against the production registry: with a simulated
session's `scope`, or with None for a plugin that registers no frame
listener, since only `live_processing` reaches the scope.

The session builds it when its host asks for plugins
(`ScopeSession.load_plugins`) and loads every installed plugin into
it; the plugins are unloaded in reverse order when the host asks
(`ScopeSession.unload_plugins`) or the session shuts down.

**Fields**

- <a id="PluginRegistry.live_processing"></a>`live_processing`: `LiveProcessingRegistry` -- Listeners on every frame the camera delivers.
- <a id="PluginRegistry.post_processing"></a>`post_processing`: `PostProcessingRegistry` -- Processors of saved files.
- <a id="PluginRegistry.ui"></a>`ui`: `UIRegistry` -- Widgets at the window's mount points.

<a id="PluginRuntimeFailure"></a>
## `lumascope.PluginRuntimeFailure`

A record ([`to_dict()`](#to_dict)).  
Held in: [`NamespaceHealth.runtime_failures`](#NamespaceHealth.runtime_failures).

The record of a plugin handler's failure, raised or returned; a record, never raised.

Not a load failure: the plugin loaded, then failed in a call the host
made to it, such as its auto-run processor. Reported once and kept in
`NamespaceHealth.runtime_failures`, naming the plugin.

**Fields**

- <a id="PluginRuntimeFailure.exc_type"></a>`exc_type`: `str` -- The name of the exception's class, or '' when the plugin failed by what it returned rather than by raising.
- <a id="PluginRuntimeFailure.hook"></a>`hook`: `str` -- What the host was calling the plugin for, such as `auto_run_on_protocol_complete`, `mount` or `ui_event`.
- <a id="PluginRuntimeFailure.message"></a>`message`: `str` -- The account of the failure given with it (a failed ProcessorResult's message, or what the host found wrong with what the plugin returned), else the exception's text.
- <a id="PluginRuntimeFailure.namespace"></a>`namespace`: `str` -- The namespace the plugin is registered in.
- <a id="PluginRuntimeFailure.plugin_name"></a>`plugin_name`: `str` -- The plugin that failed.

<a id="PluginSpec"></a>
## `lumascope.PluginSpec`

A record ([`to_dict()`](#to_dict)).  
Taken by: [`LiveProcessingRegistry.register`](#LiveProcessingRegistry.register), [`PostProcessingRegistry.register`](#PostProcessingRegistry.register), [`UIRegistry.register`](#UIRegistry.register).

What a plugin says about itself when it registers.

**Fields**

- <a id="PluginSpec.author"></a>`author`: `str = ''` -- Its author.
- <a id="PluginSpec.auto_run_on_protocol_complete"></a>`auto_run_on_protocol_complete`: `bool = False` -- For a post-processing plugin, True hands its processor the folder of every run `start_protocol` starts, whoever started it, once its files are on disk and its hyperstack build has ended; no other run is handed on.
- <a id="PluginSpec.capabilities"></a>`capabilities`: `tuple[str, ...] = ()` -- The API surfaces it uses, as dotted paths (`'scope.imaging'`). A declaration only: nothing in the host reads it, and nothing enforces it.
- <a id="PluginSpec.description"></a>`description`: `str` -- One sentence saying what the plugin does.
- <a id="PluginSpec.name"></a>`name`: `str` -- The plugin's name, unique within a namespace.
- <a id="PluginSpec.requires_lvp_version"></a>`requires_lvp_version`: `str` -- The LumaViewPro versions it runs on, as a PEP 440 version specifier: `'>=4.0.0'`, `'~=4.0.0'` (4.0.x), `'>=4.0,<5'`. The host is compared by its leading release, `X.Y.Z`, whatever follows it (`4.0.0-beta48` is 4.0.0). A value that is not a specifier, or is empty, is not met.
- <a id="PluginSpec.url"></a>`url`: `str = ''` -- Its web address.
- <a id="PluginSpec.version"></a>`version`: `str` -- The plugin's version.

<a id="PluginStatus"></a>
## `lumascope.PluginStatus`

A record ([`to_dict()`](#to_dict)).  
Held in: [`NamespaceHealth.loaded`](#NamespaceHealth.loaded).

A loaded plugin, for health reports.

**Fields**

- <a id="PluginStatus.name"></a>`name`: `str` -- The plugin's name, from its spec.
- <a id="PluginStatus.namespace"></a>`namespace`: `str` -- The namespace it registered in: `ui`, `post_processing`, `live_processing` or `rest`.
- <a id="PluginStatus.version"></a>`version`: `str` -- The plugin's version, from its spec.

<a id="PositionChanged"></a>
## `lumascope.PositionChanged`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`MotionAPI.add_position_listener`](#MotionAPI.add_position_listener).

A position event: a stage axis, and its state and position as `axis_positions` answers.

**Fields**

- <a id="PositionChanged.at"></a>`at`: `AxisPosition` -- Its state and position after the change.
- <a id="PositionChanged.axis"></a>`axis`: `StageAxis` -- The stage axis that changed: X, Y or Z.

<a id="PostProcessingRegistry"></a>
## `lumascope.PostProcessingRegistry`

Held in: [`PluginRegistry.post_processing`](#PluginRegistry.post_processing).

Plugins that process saved files.

Each registers a processor, which the host hands every folder
`start_protocol` makes when the plugin's spec asks
(`PluginSpec.auto_run_on_protocol_complete`), and which any caller
can fetch with `get` and call itself.

| Member | Summary |
|---|---|
| [`get`](#PostProcessingRegistry.get) | The processor a plugin registered, to call it directly. |
| [`names`](#PostProcessingRegistry.names) | The names of the plugins registered here. |
| [`register`](#PostProcessingRegistry.register) | Register a processor of saved files. |

<a id="PostProcessingRegistry.get"></a>
### `PostProcessingRegistry.get`

```python
def get(self, name: str) -> Callable[[str, dict, str], ProcessorResult] | None
```

Marks: in-process.  
Raises nothing.

The processor a plugin registered, to call it directly.

**Args**

- `name`: The plugin's name.

**Returns**

Callable | None: The processor, or None when no plugin of that name is registered here.

<a id="PostProcessingRegistry.names"></a>
### `PostProcessingRegistry.names`

```python
def names(self) -> tuple[str, ...]
```

Marks: in-process.  
Raises nothing.

The names of the plugins registered here.

<a id="PostProcessingRegistry.register"></a>
### `PostProcessingRegistry.register`

```python
def register(
    self,
    spec: PluginSpec,
    processor: Callable[[str, dict, str], ProcessorResult],
) -> None
```

Marks: in-process.

Register a processor of saved files.

**Args**

- `spec`: The plugin.
- `processor`: Called `processor(input_dir, manifest, output_dir)` with the folder to read, the run's manifest and the folder to write into; answers a `ProcessorResult`. After a run `start_protocol` started, `input_dir` is the run's folder, `manifest` is `{'protocol_name', 'run_dir', 'trigger_source'}` and `output_dir` is `<run folder>/<spec.name>`, made before the call, so a plugin's files are never mixed with the run's or another plugin's.

**Raises**

- `PluginRegistrationError`: `'name_taken'`, the namespace already holds a plugin of that name.

**Outcomes**

- [`PluginRegistrationError`](#PluginRegistrationError): `name_taken`

<a id="ProcessorResult"></a>
## `lumascope.ProcessorResult`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`PostProcessingRegistry.get`](#PostProcessingRegistry.get).  
Taken by: [`PostProcessingRegistry.register`](#PostProcessingRegistry.register).

What a post-processing processor answers to the host that called it.

The host logs a success with its message and what it made, and reports
a failure to the person with its message.

**Fields**

- <a id="ProcessorResult.message"></a>`message`: `str = ''` -- A one-line summary for the person using the microscope.
- <a id="ProcessorResult.outputs"></a>`outputs`: `tuple[FilePath, ...] = ()` -- The absolute paths of the files it wrote.
- <a id="ProcessorResult.success"></a>`success`: `bool` -- Whether the processor completed.

<a id="ProgramCpu"></a>
## `lumascope.ProgramCpu`

A record ([`to_dict()`](#to_dict)).  
Held in: [`HostReading.programs`](#HostReading.programs).

Another program's share of the CPU over the startup.

**Fields**

- <a id="ProgramCpu.cpu_pct"></a>`cpu_pct`: `float` -- Its share of the whole machine, in percent: 100 is every logical core busy for the whole window, as Task Manager counts.
- <a id="ProgramCpu.name"></a>`name`: `str` -- The program's process name.
- <a id="ProgramCpu.pid"></a>`pid`: `int` -- Its process id.

<a id="Protocol"></a>
## `lumascope.Protocol`

A wire client holds one as a handle: `/api/v1/handles/Protocol/{handle_id}/`.  
Returned by: [`ScopeSession.create_empty_protocol`](#ScopeSession.create_empty_protocol), [`ScopeSession.load_protocol`](#ScopeSession.load_protocol), [`ScopeSession.new_protocol`](#ScopeSession.new_protocol).  
Held in: [`RunEnded.protocol`](#RunEnded.protocol), [`RunEvents.run_ended`](#RunEvents.run_ended).  
Taken by: [`ProtocolRunner.run_autofocus_all_steps`](#ProtocolRunner.run_autofocus_all_steps), [`ProtocolRunner.run_protocol`](#ProtocolRunner.run_protocol), [`ProtocolRunner.run_single_scan`](#ProtocolRunner.run_single_scan), [`ProtocolRunner.start_autofocus_all_steps`](#ProtocolRunner.start_autofocus_all_steps), [`ProtocolRunner.start_protocol`](#ProtocolRunner.start_protocol), [`ProtocolRunner.start_single_scan`](#ProtocolRunner.start_single_scan), [`ScopeSession.add_step`](#ScopeSession.add_step), [`ScopeSession.apply_focus_to_channel_steps`](#ScopeSession.apply_focus_to_channel_steps), [`ScopeSession.apply_tiling`](#ScopeSession.apply_tiling), [`ScopeSession.apply_zstacking`](#ScopeSession.apply_zstacking), [`ScopeSession.delete_step`](#ScopeSession.delete_step), [`ScopeSession.go_to_step`](#ScopeSession.go_to_step), [`ScopeSession.point_steps_at_turret_slot`](#ScopeSession.point_steps_at_turret_slot), [`ScopeSession.protocol_size_advisory`](#ScopeSession.protocol_size_advisory), [`ScopeSession.rename_step`](#ScopeSession.rename_step), [`ScopeSession.save_protocol`](#ScopeSession.save_protocol), [`ScopeSession.set_protocol_capture_root`](#ScopeSession.set_protocol_capture_root), [`ScopeSession.set_protocol_labware`](#ScopeSession.set_protocol_labware), [`ScopeSession.set_protocol_schedule`](#ScopeSession.set_protocol_schedule), [`ScopeSession.set_step_autofocus`](#ScopeSession.set_step_autofocus), [`ScopeSession.start_go_to_step`](#ScopeSession.start_go_to_step), [`ScopeSession.turret_slot_questions`](#ScopeSession.turret_slot_questions), [`ScopeSession.update_step`](#ScopeSession.update_step).

A protocol: its steps, its plate and its schedule, and the file it is read from and written to.

| Member | Summary |
|---|---|
| [`capture_root`](#Protocol.capture_root) | The capture root as it was typed or loaded. |
| [`channel_settings`](#Protocol.channel_settings) | Each channel's Layer Settings row as its record, keyed by channel. |
| [`duration_s`](#Protocol.duration_s) | How long the protocol runs its scans, in seconds; 0 or None for one scan. |
| [`file_path`](#Protocol.file_path) | The file this protocol was last loaded from or saved to; None when it has none. |
| [`has_unsaved_changes`](#Protocol.has_unsaved_changes) | Whether the protocol has changed since it was last built, loaded or saved. |
| [`labware_id`](#Protocol.labware_id) | The catalog key of the plate the protocol's steps are placed on. |
| [`num_scans`](#Protocol.num_scans) | How many scans a full run of the protocol takes: its duration over its period, whole. |
| [`num_steps`](#Protocol.num_steps) | How many steps the protocol holds. |
| [`period_s`](#Protocol.period_s) | How often the protocol scans, in seconds; 0 or None for one scan. |
| [`step_records`](#Protocol.step_records) | Every step, in order, as its record: the step table in one read. |
| [`tiling`](#Protocol.tiling) | The tile grid this protocol's steps carry. |

<a id="Protocol.capture_root"></a>
### `Protocol.capture_root`

```python
capture_root: str  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/capture_root`.  
Raises nothing.

The capture root as it was typed or loaded.

<a id="Protocol.channel_settings"></a>
### `Protocol.channel_settings`

```python
channel_settings: dict[str, ChannelSettings]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/channel_settings`.  
Raises nothing.

Each channel's Layer Settings row as its record, keyed by channel.

A protocol loaded from a file with a 'Layer Settings' block returns
that block. One without (a v5 file, or a protocol built in memory)
has it inferred from its steps: each channel with steps yields one
record seeded from its first step, `acquire` 'video' when any of
its steps records video, else 'image'.

Every cell is its column's type (`ChannelSettings`), read once
when the file was read; a blank cell but Acquire is None, and so is
an inferred one its step cannot supply (see
_channel_settings_inferred_from_steps).

<a id="Protocol.duration_s"></a>
### `Protocol.duration_s`

```python
duration_s: float | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/duration_s`.  
Raises nothing.

How long the protocol runs its scans, in seconds; 0 or None for one scan.

<a id="Protocol.file_path"></a>
### `Protocol.file_path`

```python
file_path: Path | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/file_path`.  
Raises nothing.

The file this protocol was last loaded from or saved to; None when it has none.

<a id="Protocol.has_unsaved_changes"></a>
### `Protocol.has_unsaved_changes`

```python
has_unsaved_changes: bool  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/has_unsaved_changes`.  
Raises nothing.

Whether the protocol has changed since it was last built, loaded or saved.

Every edit that changes what a save writes counts, whichever member
made it; the session's channel controls, which a save writes as the
Layer Settings block, do not. True for a protocol no build, load or
save returned, such as a run's copy. Each read writes the protocol
out in memory, so it is asked at a decision, not polled.

<a id="Protocol.labware_id"></a>
### `Protocol.labware_id`

```python
labware_id: str  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/labware_id`.  
Raises nothing.

The catalog key of the plate the protocol's steps are placed on.

<a id="Protocol.num_scans"></a>
### `Protocol.num_scans`

```python
num_scans: int  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/num_scans`.  
Raises nothing.

How many scans a full run of the protocol takes: its duration over its period, whole.

A period of 0 or None is one scan, and so is a duration shorter than
one period: a run captures its first scan before any period elapses.

<a id="Protocol.num_steps"></a>
### `Protocol.num_steps`

```python
num_steps: int  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/num_steps`.  
Raises nothing.

How many steps the protocol holds.

<a id="Protocol.period_s"></a>
### `Protocol.period_s`

```python
period_s: float | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/period_s`.  
Raises nothing.

How often the protocol scans, in seconds; 0 or None for one scan.

<a id="Protocol.step_records"></a>
### `Protocol.step_records`

```python
step_records: tuple[StepRecord, ...]  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/step_records`.  
Raises nothing.

Every step, in order, as its record: the step table in one read.

<a id="Protocol.tiling"></a>
### `Protocol.tiling`

```python
tiling: str | None  # property
```

Marks: reads (changes nothing).  
Route: `GET /api/v1/handles/Protocol/{handle_id}/tiling`.  
Raises nothing.

The tile grid this protocol's steps carry.

Each tile group (the tiles `ScopeSession.new_protocol` or
`ScopeSession.apply_tiling` made from one step) is read for its
grid, and a step whose tile is empty counts as untiled, whatever its
tile group says. `'1x1'` when no step carries a tile; the grid's
label from `ScopeSession.tiling_config`'s `available`
(`'3x3'`) when every group forms that grid; `'Mixed'` for tiled
steps beside untiled ones, two grids, or a group missing tiles (a
protocol made before a tile outside the travel was refused, whose
edge wells' tiles were skipped); None when every group is tiled in a
layout this installation does not offer, which only a hand-edited
file produces.

<a id="ProtocolRunner"></a>
## `lumascope.ProtocolRunner`

A wire client holds one as a handle: `/api/v1/handles/ProtocolRunner/{handle_id}/`.  
Returned by: [`ScopeSession.protocol_runner`](#ScopeSession.protocol_runner).

GUI-independent protocol runner wrapping the session's
SequencedCaptureRunner.

One engine per session: the runner wraps the session-composed
instance rather than constructing a second one, so the GUI, L2, and
REST all drive (and observe) the same run state behind the same
claim.

| Member | Summary |
|---|---|
| [`run_autofocus`](#ProtocolRunner.run_autofocus) | `start_autofocus`, waited for: returns the run's outcome once it has let go of the scope. |
| [`run_autofocus_all_steps`](#ProtocolRunner.run_autofocus_all_steps) | `start_autofocus_all_steps`, waited for: returns the run's outcome once it has let go of the scope. |
| [`run_composite`](#ProtocolRunner.run_composite) | Capture one frame per acquiring channel and merge them. |
| [`run_protocol`](#ProtocolRunner.run_protocol) | `start_protocol`, waited for: returns the run's outcome once it has let go of the scope. |
| [`run_single_scan`](#ProtocolRunner.run_single_scan) | `start_single_scan`, waited for: returns the run's outcome once it has let go of the scope. |
| [`run_zstack`](#ProtocolRunner.run_zstack) | `start_zstack`, waited for: returns the run's outcome once it has let go of the scope. |
| [`start_autofocus`](#ProtocolRunner.start_autofocus) | Autofocus once on `channel`, at the current stage position. |
| [`start_autofocus_all_steps`](#ProtocolRunner.start_autofocus_all_steps) | Autofocus at every step of `protocol`, and write the focus into it. |
| [`start_composite`](#ProtocolRunner.start_composite) | Assemble a composite run and launch it, returning once committed. |
| [`start_protocol`](#ProtocolRunner.start_protocol) | Run a full protocol (multiple scans over time). |
| [`start_single_scan`](#ProtocolRunner.start_single_scan) | Run a single scan through the protocol steps. |
| [`start_zstack`](#ProtocolRunner.start_zstack) | Capture a z-stack on `channel`, around the current stage position. |

<a id="ProtocolRunner.run_autofocus"></a>
### `ProtocolRunner.run_autofocus`

```python
def run_autofocus(
    self,
    channel: str | None,
    *,
    save_characterization_data: bool = False,
    sequence_name: str = 'autofocus',
    parent_dir: FilePath | None = None,
    events: RunEvents | None = None,
    claim: HeldClaim | None = None,
    timeout_s: float | None = None,
) -> RunOutcome
```

Marks: in-process; enters: `lane_call`, `lane_override`, `guarded_write`.

`start_autofocus`, waited for: returns the run's outcome once it has let go of the scope.

A run that ends any way returns its outcome, a stopped one included.

**Args**

- `channel`: Which channel to focus on ('BF', 'Ex488', ...).
- `save_characterization_data`: Whether to write the focus scores the sweep measured; the outcome says whether the file was written and names it.
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: Where characterization data goes; None for `Autofocus Characterization` under the live folder. Unused when no data is saved.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `claim`: A claim the caller holds, the one `session.diagnostic_claim()` yields, to run under instead of taking the scope; None takes the scope for this run alone.
- `timeout_s`: How long to wait for the run to end, in seconds, from 0 to 30 days; None waits for its end.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout_s` is not a wait from 0 to 30 days; or `'channel_unknown'`, or `'no_channel_selected'` for None, as `start_autofocus`. Nothing was started.
- `AxisMovingError`: `'axis_moving'`, as `start_autofocus`. Nothing was started.
- `HardwareCommandRefusedError`: `'not_connected'` or `'activity_ended'`, as `start_autofocus`. Nothing was started.
- `ObjectiveUnknownError`: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'` or `'none_selected'`, as `start_autofocus`. Nothing was started.
- `ProtocolRunRefusedError`: As `start_autofocus`; nothing was started: `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `RunCheckFailedError`: `'validation_crashed'`, as `start_autofocus`.
- `CameraReadFailedError`: `'camera_read_failed'`, as `start_autofocus`.
- `BoardNoReplyError`: `'board_no_reply'`, as `start_autofocus`.
- `BoardPortFailedError`: `'board_port_failed'`, as `start_autofocus`.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, as `start_autofocus`.
- `BoardReportedError`: `'board_reported_error'`, as `start_autofocus`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_autofocus`. Nothing was started.
- `RunWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout_s` ran out; its `operation` holds the run, still going.

**Outcomes**

- [`AxisMovingError`](#AxisMovingError): `axis_moving`
- [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`
- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`, `not_connected`
- [`RunWaitExpiredError`](#RunWaitExpiredError): `still_running`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`, `channel_unknown`, `no_channel_selected`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`
- [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`
- [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`
- [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`
- [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`
- [`BoardReportedError`](#BoardReportedError): `board_reported_error`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.run_autofocus_all_steps"></a>
### `ProtocolRunner.run_autofocus_all_steps`

```python
def run_autofocus_all_steps(
    self,
    protocol: Protocol,
    *,
    events: RunEvents | None = None,
    timeout_s: float | None = None,
) -> RunOutcome
```

Marks: in-process; enters: `lane_call`, `lane_override`, `guarded_write`.

`start_autofocus_all_steps`, waited for: returns the run's outcome once it has let go of the scope.

A run that ends any way returns its outcome, a stopped one included.

**Args**

- `protocol`: The protocol to focus; only its Z values are written.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `timeout_s`: How long to wait for the run to end, in seconds, from 0 to 30 days; None waits for its end.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout_s` is not a wait from 0 to 30 days. Nothing was started.
- `ProtocolRunRefusedError`: As `start_autofocus_all_steps`; nothing was started: `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `HardwareCommandRefusedError`: `'not_connected'`, as `start_autofocus_all_steps`.
- `RunCheckFailedError`: `'validation_crashed'`, as `start_autofocus_all_steps`.
- `CameraReadFailedError`: `'camera_read_failed'`, as `start_autofocus_all_steps`.
- `BoardNoReplyError`: `'board_no_reply'`, as `start_autofocus_all_steps`.
- `BoardPortFailedError`: `'board_port_failed'`, as `start_autofocus_all_steps`.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, as `start_autofocus_all_steps`.
- `BoardReportedError`: `'board_reported_error'`, as `start_autofocus_all_steps`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_autofocus_all_steps`. Nothing was started.
- `RunWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout_s` ran out; its `operation` holds the run, still going.

**Outcomes**

- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`, `not_connected`
- [`RunWaitExpiredError`](#RunWaitExpiredError): `still_running`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`
- [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`
- [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`
- [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`
- [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`
- [`BoardReportedError`](#BoardReportedError): `board_reported_error`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.run_composite"></a>
### `ProtocolRunner.run_composite`

```python
def run_composite(
    self,
    *,
    sequence_name: str = 'composite',
    parent_dir: FilePath | None = None,
    events: RunEvents | None = None,
    timeout_s: float | None = None,
) -> RunOutcome
```

Marks: in-process; enters: `lane_call`, `lane_override`, `guarded_write`.

Capture one frame per acquiring channel and merge them.

A composite is a single-position run through the same engine as
every other run kind: one step per channel at the current stage
position, each at its own stored focus, followed by the merge that
combines them into one image.

The channel set, the capture format and the depth all come from the
settings snapshot rather than from any widget, so a headless caller
gets the same run a GUI click does.

The merged artifact is the run's real product, so this BLOCKS until
the merge settles and returns the run's outcome, the artifact's path
on it. A run that reported 'completed' while the merged file was
missing would be indistinguishable from a successful one to every
headless caller, which is the boundary this run kind exists to fix.
A composite is merged from every channel asked for or not at all: a
channel that captured nothing leaves no composite, the run's status
'incomplete' with the failed channels in `captures`.

**Args**

- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: Parent directory for output. Defaults to 'Manual/Composites' under the live folder, as start_composite.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `timeout_s`: How long to wait for the run and its merge; None waits for them to end.

**Returns**

The run's RunOutcome: `artifact_path` the merged composite, `status` 'completed' or 'incomplete', and `captures` what each channel produced.

**Raises**

- `ProtocolRunRefusedError`: As `start_composite`; nothing was started: `'composite_needs_two_channels'`, `'composite_two_transmitted_channels'`, `'composite_video_channel'`, `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `RunCheckFailedError`: `'validation_crashed'`, as `start_composite`.
- `CameraReadFailedError`: `'camera_read_failed'`, as `start_composite`.
- `BoardNoReplyError`: `'board_no_reply'`, as `start_composite`.
- `BoardPortFailedError`: `'board_port_failed'`, as `start_composite`.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, as `start_composite`.
- `BoardReportedError`: `'board_reported_error'`, as `start_composite`.
- `AxisMovingError`: `'axis_moving'`, as `start_composite`. Nothing was started.
- `HardwareCommandRefusedError`: `'not_connected'`, as `start_composite`. Nothing was started.
- `ObjectiveUnknownError`: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'` or `'none_selected'`, as `start_composite`. Nothing was started.
- `CompositeFailedError`: no composite was produced, so a caller can tell an aborted run from a failed merge: `'run_not_completed'`, the run ended before it completed, its ending in `run_ending`; or the merge produced no file, `'no_run_dir'`, the run has no folder to merge from, `'no_composite_config'`, it carries no composite thresholds, `'merge_failed'`, the merge finished without writing a file, `'merge_error'`, the merge failed, what it failed with in `merge_failure`, `'merge_not_started'`, the merge did not start, or `'cleanup_error'`, the run's cleanup failed while it settled the run's outcome.
- `RunWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout_s` ran out before the run or its merge ended; its `operation` holds the run, still going.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_composite`. Nothing was started.
- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout_s` is not a wait from 0 to 30 days. Nothing was started.

**Outcomes**

- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`, `composite_needs_two_channels`, `composite_two_transmitted_channels`, `composite_video_channel`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`, `not_connected`
- [`AxisMovingError`](#AxisMovingError): `axis_moving`
- [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`
- [`RunWaitExpiredError`](#RunWaitExpiredError): `still_running`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`
- [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`
- [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`
- [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`
- [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`
- [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`
- [`BoardReportedError`](#BoardReportedError): `board_reported_error`
- [`CompositeFailedError`](#CompositeFailedError): `run_not_completed`, `no_run_dir`, `no_composite_config`, `merge_failed`, `merge_error`, `merge_not_started`, `cleanup_error`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.run_protocol"></a>
### `ProtocolRunner.run_protocol`

```python
def run_protocol(
    self,
    protocol: Protocol,
    *,
    sequence_name: str = 'protocol',
    parent_dir: FilePath | None = None,
    enable_image_saving: bool = True,
    events: RunEvents | None = None,
    timeout_s: float | None = None,
) -> RunOutcome
```

Marks: in-process; enters: `lane_call`, `lane_override`, `guarded_write`.

`start_protocol`, waited for: returns the run's outcome once it has let go of the scope.

A run that ends any way returns its outcome, a stopped one included.

**Args**

- `protocol`: The protocol whose steps, period and duration the run follows.
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: The folder the run's own folder is made in; None for `ProtocolData` under the live folder.
- `enable_image_saving`: Whether the captured images are saved.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `timeout_s`: How long to wait for the run to end, in seconds, from 0 to 30 days; None waits for its end.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout_s` is not a wait from 0 to 30 days. Nothing was started.
- `ProtocolRunRefusedError`: As `start_protocol`; nothing was started: `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `HardwareCommandRefusedError`: `'not_connected'`, as `start_protocol`.
- `RunCheckFailedError`: `'validation_crashed'`, as `start_protocol`.
- `CameraReadFailedError`: `'camera_read_failed'`, as `start_protocol`.
- `BoardNoReplyError`: `'board_no_reply'`, as `start_protocol`.
- `BoardPortFailedError`: `'board_port_failed'`, as `start_protocol`.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, as `start_protocol`.
- `BoardReportedError`: `'board_reported_error'`, as `start_protocol`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_protocol`. Nothing was started.
- `RunWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout_s` ran out; its `operation` holds the run, still going.

**Outcomes**

- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`, `not_connected`
- [`RunWaitExpiredError`](#RunWaitExpiredError): `still_running`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`
- [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`
- [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`
- [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`
- [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`
- [`BoardReportedError`](#BoardReportedError): `board_reported_error`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.run_single_scan"></a>
### `ProtocolRunner.run_single_scan`

```python
def run_single_scan(
    self,
    protocol: Protocol,
    *,
    sequence_name: str = 'scan',
    parent_dir: FilePath | None = None,
    enable_image_saving: bool = True,
    events: RunEvents | None = None,
    return_to_position: PlateLocation | None = None,
    timeout_s: float | None = None,
) -> RunOutcome
```

Marks: in-process; enters: `lane_call`, `lane_override`, `guarded_write`.

`start_single_scan`, waited for: returns the run's outcome once it has let go of the scope.

A run that ends any way returns its outcome, a stopped one included.

**Args**

- `protocol`: The protocol whose steps the scan runs.
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: The folder the run's own folder is made in; None for `ProtocolData` under the live folder.
- `enable_image_saving`: Whether the captured images are saved.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `return_to_position`: Where to return once the scan ends, on the protocol's plate; an axis that is None is left where the scan left it. None returns nowhere.
- `timeout_s`: How long to wait for the run to end, in seconds, from 0 to 30 days; None waits for its end.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout_s` is not a wait from 0 to 30 days. Nothing was started.
- `ProtocolRunRefusedError`: As `start_single_scan`; nothing was started: `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `HardwareCommandRefusedError`: `'not_connected'`, as `start_single_scan`.
- `RunCheckFailedError`: `'validation_crashed'`, as `start_single_scan`.
- `CameraReadFailedError`: `'camera_read_failed'`, as `start_single_scan`.
- `BoardNoReplyError`: `'board_no_reply'`, as `start_single_scan`.
- `BoardPortFailedError`: `'board_port_failed'`, as `start_single_scan`.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, as `start_single_scan`.
- `BoardReportedError`: `'board_reported_error'`, as `start_single_scan`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_single_scan`. Nothing was started.
- `RunWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout_s` ran out; its `operation` holds the run, still going.

**Outcomes**

- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`, `not_connected`
- [`RunWaitExpiredError`](#RunWaitExpiredError): `still_running`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`
- [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`
- [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`
- [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`
- [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`
- [`BoardReportedError`](#BoardReportedError): `board_reported_error`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.run_zstack"></a>
### `ProtocolRunner.run_zstack`

```python
def run_zstack(
    self,
    channel: str | None,
    *,
    sequence_name: str = 'zstack',
    parent_dir: FilePath | None = None,
    events: RunEvents | None = None,
    return_to_start: bool = True,
    enable_image_saving: bool = True,
    timeout_s: float | None = None,
) -> RunOutcome
```

Marks: in-process; enters: `lane_call`, `lane_override`, `guarded_write`.

`start_zstack`, waited for: returns the run's outcome once it has let go of the scope.

A run that ends any way returns its outcome, a stopped one included.

**Args**

- `channel`: Which channel to capture ('BF', 'Ex488', ...).
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: The folder the run's own folder is made in; None for `Manual/Z-Stacks` under the live folder.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `return_to_start`: Whether to put the stage back where the stack was centered when the run ends; a press of STOP (`stop_motion`) leaves it where it stopped.
- `enable_image_saving`: Whether the slices are written.
- `timeout_s`: How long to wait for the run to end, in seconds, from 0 to 30 days; None waits for its end.

**Raises**

- `ArgumentRefusedError`: `'not_a_number'` or `'out_of_range'`, `timeout_s` is not a wait from 0 to 30 days; or `'channel_unknown'`, or `'no_channel_selected'` for None, as `start_zstack`. Nothing was started.
- `AxisMovingError`: `'axis_moving'`, as `start_zstack`. Nothing was started.
- `HardwareCommandRefusedError`: `'not_connected'`, as `start_zstack`. Nothing was started.
- `ObjectiveUnknownError`: `'slot_unknown'`, `'slot_unassigned'`, `'not_in_catalog'` or `'none_selected'`, as `start_zstack`. Nothing was started.
- `ProtocolRunRefusedError`: As `start_zstack`; nothing was started: `'zstack_not_configured'`, `'zslices_outside_travel'`, `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `RunCheckFailedError`: `'validation_crashed'`, as `start_zstack`.
- `CameraReadFailedError`: `'camera_read_failed'`, as `start_zstack`.
- `BoardNoReplyError`: `'board_no_reply'`, as `start_zstack`.
- `BoardPortFailedError`: `'board_port_failed'`, as `start_zstack`.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, as `start_zstack`.
- `BoardReportedError`: `'board_reported_error'`, as `start_zstack`.
- `BlockingCallRefusedError`: `'wait_on_ui_thread'`, called on the UI thread, whose form is `start_zstack`. Nothing was started.
- `RunWaitExpiredError`: `'still_running'`, a `TimeoutError`: `timeout_s` ran out; its `operation` holds the run, still going.

**Outcomes**

- [`AxisMovingError`](#AxisMovingError): `axis_moving`
- [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`
- [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`, `zstack_not_configured`, `zslices_outside_travel`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`, `not_connected`
- [`RunWaitExpiredError`](#RunWaitExpiredError): `still_running`
- [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`, `activity_ended`, `not_connected`, `scope_disconnected`
- [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- [`ArgumentRefusedError`](#ArgumentRefusedError): `not_a_number`, `out_of_range`, `channel_unknown`, `no_channel_selected`
- [`BlockingCallRefusedError`](#BlockingCallRefusedError): `wait_on_ui_thread`, `blocking_on_worker`, `blocking_inline`
- [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`
- [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`
- [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`
- [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`
- [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`
- [`BoardReportedError`](#BoardReportedError): `board_reported_error`
- [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.start_autofocus"></a>
### `ProtocolRunner.start_autofocus`

```python
def start_autofocus(
    self,
    channel: str | None,
    *,
    save_characterization_data: bool = False,
    sequence_name: str = 'autofocus',
    parent_dir: FilePath | None = None,
    events: RunEvents | None = None,
    claim: HeldClaim | None = None,
) -> Operation[RunOutcome]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `lane_override`, `guarded_write`.  
Route: `POST /api/v1/handles/ProtocolRunner/{handle_id}/start_autofocus`.

Autofocus once on `channel`, at the current stage position.

A one-position, one-channel run with autofocus on, saving no images
and no run artifacts, that leaves the stage at the focus it found.

The Z it chose is saved as `channel`'s focus, the Z every new step
of the channel is born at, before the run lets go of the scope, so
it is saved when `result()` returns; the outcome's
`focus_written` says whether it was. A run that chose no Z leaves
the focus as it was, however it ended. A run under a `claim` saves
none: it acts inside the caller's activity, which decides what it
keeps from the outcome's `autofocus_z_um`.

The channel has no default: an autofocus on a channel nobody chose
is not a useful answer. Everything else comes from the settings, so
this run and an autofocus in LumaViewPro's window resolve the same
way.

The stage is deliberately left where the focus was found, and there
is no return-to-position input: ending at the focus is the point.
A caller sweeping the same field repeatedly sets its own Z between
runs, which it must do anyway for the measurements to be comparable.

**Args**

- `channel`: Which channel to focus on ('BF', 'Ex488', ...).
- `save_characterization_data`: Whether to write the per-position focus scores this sweep measured. Off by default: a caller that does not ask for data gets no folder. When on, the run's outcome names the file once it was written (autofocus_data_path), which is the only way a headless caller can tell a delivered file from a requested one.
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: Where characterization data goes. Defaults to 'Autofocus Characterization' under the live folder, where LumaViewPro's window puts it too. Unused when no data is saved: that run writes nowhere, so where it would have written cannot refuse it.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `claim`: A claim the caller holds -- the one `session.diagnostic_claim()` yields -- to run under instead of taking the scope. The run acts inside the caller's activity and cannot release its claim; it is refused if that claim no longer holds. None takes the scope for this run alone. The run is attended -- its failures are shown -- unless it runs under a claim.

**Returns**

The run's operation, to wait on or to ignore; its result() is the run's outcome.

**Raises**

- `AxisMovingError`: `'axis_moving'`, an axis is moving, so the position the run is built around is a place it is passing through. Nothing is started.
- `ArgumentRefusedError`: `'channel_unknown'`, or `'no_channel_selected'` for None; asked before anything is read from the scope, after the control session.
- `HardwareCommandRefusedError`: `'not_connected'`, the motor controller is not connected, so the position the run is built around cannot be read; or `'activity_ended'`, the `claim` no longer holds and nothing else holds the scope. Nothing is started.
- `ObjectiveUnknownError`: The objective in the light path is unknown, so the focus could not say what it was found with. On a turret scope `'slot_unknown'`, `'slot_unassigned'` or `'not_in_catalog'`: the slot in the light path is not known, has no objective, or has one the catalog lacks. Without a turret `'none_selected'`: no objective has been confirmed. Nothing is started.
- `ProtocolRunRefusedError`: The runner refused the request; no state was committed. Any run is refused for `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `RunCheckFailedError`: `'validation_crashed'`, the protocol's validation failed inside LumaViewPro.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera did not answer its grab state.
- `BoardNoReplyError`: `'board_no_reply'`, the motor board did not answer the interlocks read.
- `BoardPortFailedError`: `'board_port_failed'`, the port to the motor board failed.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, the motor board's answer to the interlocks read could not be read.
- `BoardReportedError`: `'board_reported_error'`, the motor board refused the interlocks read.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`, `no_channel_selected`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`
- 500: [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`; [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`; [`BoardReportedError`](#BoardReportedError): `board_reported_error`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `not_connected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.start_autofocus_all_steps"></a>
### `ProtocolRunner.start_autofocus_all_steps`

```python
def start_autofocus_all_steps(
    self,
    protocol: Protocol,
    *,
    events: RunEvents | None = None,
) -> Operation[RunOutcome]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `lane_override`, `guarded_write`.  
Route: `POST /api/v1/handles/ProtocolRunner/{handle_id}/start_autofocus_all_steps`.

Autofocus at every step of `protocol`, and write the focus into it.

One scan that visits each step with autofocus on, whatever each
step's own autofocus setting, and captures nothing. Each step whose
autofocus found a focus takes it as its Z, written before the run
lets go of the scope, so it is in the protocol when run_ended is
sent. A step not reached, or whose autofocus found nothing, keeps
its Z. A scan stopped or failed partway keeps what it found and
tells how many steps were focused, once ('Autofocus Scan Ended
Early').

The focus belongs to the steps it was found at, so a protocol whose
steps changed during the scan -- a different number of them, or a
step at a different position, channel or objective -- is left
unchanged, and the person is told once ('Focus Not Saved'). The
outcome's focus_written says which happened.

**Args**

- `protocol`: The protocol to focus. Its autofocus settings are not changed; only its Z values are written.
- `events`: The run's event handlers (`RunEvents`); None for none.

**Returns**

The run's operation, to wait on or to ignore; its result() is the run's outcome.

**Raises**

- `ProtocolRunRefusedError`: The runner refused the request; no state was committed. Any run is refused for `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `HardwareCommandRefusedError`: `'not_connected'`, the motor controller is gone.
- `RunCheckFailedError`: `'validation_crashed'`, the protocol's validation failed inside LumaViewPro.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera did not answer its grab state.
- `BoardNoReplyError`: `'board_no_reply'`, the motor board did not answer the interlocks read.
- `BoardPortFailedError`: `'board_port_failed'`, the port to the motor board failed.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, the motor board's answer to the interlocks read could not be read.
- `BoardReportedError`: `'board_reported_error'`, the motor board refused the interlocks read.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`; [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`; [`BoardReportedError`](#BoardReportedError): `board_reported_error`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `not_connected`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.start_composite"></a>
### `ProtocolRunner.start_composite`

```python
def start_composite(
    self,
    *,
    sequence_name: str = 'composite',
    parent_dir: FilePath | None = None,
    events: RunEvents | None = None,
) -> Operation[RunOutcome]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `lane_override`, `guarded_write`.  
Route: `POST /api/v1/handles/ProtocolRunner/{handle_id}/start_composite`.

Assemble a composite run and launch it, returning once committed.

The form of `run_composite` that does not wait: a caller that
must not block, such as a UI thread, gets the same run and waits on
its operation or not.

**Args**

- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: Parent directory for output. Defaults to 'Manual/Composites' under the live folder, where LumaViewPro's window puts its composites too.
- `events`: The run's event handlers (`RunEvents`); None for none.

**Returns**

The run's operation, to wait on or to ignore; its result() is the run's outcome.

**Raises**

- `AxisMovingError`: `'axis_moving'`, an axis is moving, so the position the run is built around is a place it is passing through. Nothing is started.
- `HardwareCommandRefusedError`: `'not_connected'`, the motor controller is not connected, so the position the run is built around cannot be read. Nothing is started.
- `ObjectiveUnknownError`: The objective in the light path is unknown, so no frame could say what it was taken with. On a turret scope `'slot_unknown'`, `'slot_unassigned'` or `'not_in_catalog'`: the slot in the light path is not known, has no objective, or has one the catalog lacks. Without a turret `'none_selected'`: no objective has been confirmed. Nothing is started.
- `ProtocolRunRefusedError`: The run was refused before any state was committed. A composite is refused besides for `'composite_needs_two_channels'`, fewer than two channels are set to capture an image, so nothing could be merged; `'composite_two_transmitted_channels'` or `'composite_video_channel'`. Any run is refused for `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `RunCheckFailedError`: `'validation_crashed'`, the protocol's validation failed inside LumaViewPro.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera did not answer its grab state.
- `BoardNoReplyError`: `'board_no_reply'`, the motor board did not answer the interlocks read.
- `BoardPortFailedError`: `'board_port_failed'`, the port to the motor board failed.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, the motor board's answer to the interlocks read could not be read.
- `BoardReportedError`: `'board_reported_error'`, the motor board refused the interlocks read.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `composite_needs_two_channels`, `composite_two_transmitted_channels`, `composite_video_channel`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`; [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`; [`BoardReportedError`](#BoardReportedError): `board_reported_error`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `not_connected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.start_protocol"></a>
### `ProtocolRunner.start_protocol`

```python
def start_protocol(
    self,
    protocol: Protocol,
    *,
    sequence_name: str = 'protocol',
    parent_dir: FilePath | None = None,
    enable_image_saving: bool = True,
    events: RunEvents | None = None,
) -> Operation[RunOutcome]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `lane_override`, `guarded_write`.  
Route: `POST /api/v1/handles/ProtocolRunner/{handle_id}/start_protocol`.

Run a full protocol (multiple scans over time).

**Args**

- `protocol`: Protocol defining the steps, period, and duration
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path
- `parent_dir`: Parent directory for output
- `enable_image_saving`: Whether to save captured images
- `events`: The run's event handlers (`RunEvents`); None for none.

**Returns**

The run's operation. Its result() is the run's outcome -- the status, reason, title and message the run ended with -- once the run has let go of the scope and its run_ended has been delivered.

**Raises**

- `ProtocolRunRefusedError`: The run was refused before any state was committed; no operation is returned and no run is started. Any run is refused for `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `HardwareCommandRefusedError`: `'not_connected'`, the motor controller is gone.
- `RunCheckFailedError`: `'validation_crashed'`, the protocol's validation failed inside LumaViewPro.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera did not answer its grab state.
- `BoardNoReplyError`: `'board_no_reply'`, the motor board did not answer the interlocks read.
- `BoardPortFailedError`: `'board_port_failed'`, the port to the motor board failed.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, the motor board's answer to the interlocks read could not be read.
- `BoardReportedError`: `'board_reported_error'`, the motor board refused the interlocks read.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`; [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`; [`BoardReportedError`](#BoardReportedError): `board_reported_error`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `not_connected`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.start_single_scan"></a>
### `ProtocolRunner.start_single_scan`

```python
def start_single_scan(
    self,
    protocol: Protocol,
    *,
    sequence_name: str = 'scan',
    parent_dir: FilePath | None = None,
    enable_image_saving: bool = True,
    events: RunEvents | None = None,
    return_to_position: PlateLocation | None = None,
) -> Operation[RunOutcome]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `lane_override`, `guarded_write`.  
Route: `POST /api/v1/handles/ProtocolRunner/{handle_id}/start_single_scan`.

Run a single scan through the protocol steps.

**Args**

- `protocol`: Protocol defining the steps to execute
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path
- `parent_dir`: Parent directory for output (defaults to settings['live_folder']/ProtocolData)
- `enable_image_saving`: Whether to save captured images
- `events`: The run's event handlers (`RunEvents`); None for none.
- `return_to_position`: Where to return once the scan ends, on the protocol's plate, since the run moves in its protocol's frame; an axis that is None is left where the scan left it. None returns nowhere.

**Returns**

The run's operation. Its result() is the run's outcome -- the status, reason, title and message the run ended with -- once the run has let go of the scope and its run_ended has been delivered.

**Raises**

- `ProtocolRunRefusedError`: The run was refused before any state was committed; no operation is returned and no run is started; `'positions_outside_travel'` among the refusals, a step or `return_to_position` outside the stage's travel. Any run is refused for `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `ArgumentRefusedError`: `'not_a_number'`, an axis of `return_to_position` is NaN; no run is started.
- `HardwareCommandRefusedError`: `'not_connected'`, the motor controller is gone.
- `RunCheckFailedError`: `'validation_crashed'`, the protocol's validation failed inside LumaViewPro.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera did not answer its grab state.
- `BoardNoReplyError`: `'board_no_reply'`, the motor board did not answer the interlocks read.
- `BoardPortFailedError`: `'board_port_failed'`, the port to the motor board failed.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, the motor board's answer to the interlocks read could not be read.
- `BoardReportedError`: `'board_reported_error'`, the motor board refused the interlocks read.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `positions_outside_travel`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`; [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`; [`BoardReportedError`](#BoardReportedError): `board_reported_error`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `not_connected`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolRunner.start_zstack"></a>
### `ProtocolRunner.start_zstack`

```python
def start_zstack(
    self,
    channel: str | None,
    *,
    sequence_name: str = 'zstack',
    parent_dir: FilePath | None = None,
    events: RunEvents | None = None,
    return_to_start: bool = True,
    enable_image_saving: bool = True,
) -> Operation[RunOutcome]
```

Marks: stopped by [`Operation.stop`](#Operation.stop); enters: `lane_call`, `lane_override`, `guarded_write`.  
Route: `POST /api/v1/handles/ProtocolRunner/{handle_id}/start_zstack`.

Capture a z-stack on `channel`, around the current stage position.

The one implementation of a z-stack run, for a script and for
LumaViewPro's window alike: a one-position, one-channel run that
expands into one step per slice. The slices are its product, so
unlike an autofocus this one saves its images unless you say
otherwise.

The stack's range, step size and reference -- whether the current
position is the top, center or bottom of the sweep -- come from the
settings, as does everything else about the capture. The channel
has no default, as for `start_autofocus`.

Autofocus is off for this run, so the stack is built around the
current stage position. With autofocus on, a z-stack is focused
once: a sweep at its first slice, centered on the reference slice,
and every slice is then placed around the focus it found. A
protocol's z-stack whose channel autofocuses is focused that way
(`add_step` with `use_zstacking=True`).

**Args**

- `channel`: Which channel to capture ('BF', 'Ex488', ...).
- `sequence_name`: The name of the protocol file the run saves in its folder ('.tsv' added): a name, not a path.
- `parent_dir`: Parent directory for output. Defaults to 'Manual/Z-Stacks' under the live folder, where LumaViewPro's window puts its z-stacks too.
- `events`: The run's event handlers (`RunEvents`); None for none.
- `return_to_start`: Whether to put the stage back where the stack was centered when the run ends; a press of STOP (`stop_motion`) leaves it where it stopped. On by default, because a stack leaves Z at whichever end it finished on, which is not where the operator was looking. A bool rather than a position, so a caller cannot hand back coordinates in a frame this run never used.
- `enable_image_saving`: Whether the slices are written. On by default; off, the stack moves and captures and writes no file, to exercise the stage without filling the disk.

**Returns**

The run's operation, to wait on or to ignore; its result() is the run's outcome.

**Raises**

- `AxisMovingError`: `'axis_moving'`, an axis is moving, so the position the run is built around is a place it is passing through. Nothing is started.
- `ArgumentRefusedError`: `'channel_unknown'`, or `'no_channel_selected'` for None; asked before anything is read from the scope, after the control session.
- `HardwareCommandRefusedError`: `'not_connected'`, the motor controller is not connected, so the position the run is built around cannot be read. Nothing is started.
- `ObjectiveUnknownError`: The objective in the light path is unknown, so no slice could say what it was taken with. On a turret scope `'slot_unknown'`, `'slot_unassigned'` or `'not_in_catalog'`: the slot in the light path is not known, has no objective, or has one the catalog lacks. Without a turret `'none_selected'`: no objective has been confirmed. Nothing is started.
- `ProtocolRunRefusedError`: The runner refused the request; no state was committed. The stack is refused as it is built, around the stage's Z, for `'zstack_not_configured'`, a range or a step size that is not above 0, or `'zslices_outside_travel'`, a slice past Z's travel. Any run is refused for `'already_running'`, `'autofocus_running'`, `'camera_not_delivering'`, `'camera_not_streaming'`, `'camera_range_unread'`, `'capture_location_unusable'`, `'channel_unknown'`, `'disk_space_insufficient'`, `'empty_protocol'`, `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'`, `'frame_size_unknown'`, `'lid_open_before_motion'`, `'not_connected'`, `'not_on_this_scope'`, `'objective_not_mounted'`, `'objectives_require_turret'`, `'position_unknown'`, `'positions_outside_travel'`, `'positions_unreachable'`, `'post_processing_running'`, `'recording_active'`, `'sequence_name_invalid'`, `'stage_unpowered_before_motion'`, `'step_position_missing'`, `'turret_objectives_unassigned'`, `'turret_slot_ambiguous'`, `'turret_slot_reassigned'` or `'validation_failed'`.
- `RunCheckFailedError`: `'validation_crashed'`, the protocol's validation failed inside LumaViewPro.
- `CameraReadFailedError`: `'camera_read_failed'`, the camera did not answer its grab state.
- `BoardNoReplyError`: `'board_no_reply'`, the motor board did not answer the interlocks read.
- `BoardPortFailedError`: `'board_port_failed'`, the port to the motor board failed.
- `BoardReplyUnreadableError`: `'board_reply_unreadable'`, the motor board's answer to the interlocks read could not be read.
- `BoardReportedError`: `'board_reported_error'`, the motor board refused the interlocks read.

**Outcomes by REST status**

The route answers `202` with the operation's job. An outcome below is the route's answer when the call raises it, and otherwise the error the job ends with ([Jobs](guide/rest.md#jobs)); the member's **Raises** says which.

- 409: [`AxisMovingError`](#AxisMovingError): `axis_moving`; [`ObjectiveUnknownError`](#ObjectiveUnknownError): `slot_unknown`, `slot_unassigned`, `not_in_catalog`, `none_selected`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `already_running`, `autofocus_running`, `camera_not_delivering`, `camera_not_streaming`, `camera_range_unread`, `capture_location_unusable`, `disk_space_insufficient`, `exclusive_activity_running`, `files_writing`, `files_writing_stalled`, `frame_size_unknown`, `lid_open_before_motion`, `objective_not_mounted`, `position_unknown`, `post_processing_running`, `recording_active`, `stage_unpowered_before_motion`, `turret_objectives_unassigned`, `turret_slot_ambiguous`, `turret_slot_reassigned`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `exclusive_activity_running`; [`ControlSessionRefusedError`](#ControlSessionRefusedError): `control_session_held`
- 422: [`ArgumentRefusedError`](#ArgumentRefusedError): `channel_unknown`, `no_channel_selected`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `zstack_not_configured`, `zslices_outside_travel`, `channel_unknown`, `empty_protocol`, `not_on_this_scope`, `objectives_require_turret`, `positions_outside_travel`, `positions_unreachable`, `sequence_name_invalid`, `step_position_missing`, `validation_failed`; [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `activity_ended`
- 500: [`RunCheckFailedError`](#RunCheckFailedError): `validation_crashed`; [`CameraReadFailedError`](#CameraReadFailedError): `camera_read_failed`; [`BoardNoReplyError`](#BoardNoReplyError): `board_no_reply`; [`BoardPortFailedError`](#BoardPortFailedError): `board_port_failed`; [`BoardReplyUnreadableError`](#BoardReplyUnreadableError): `board_reply_unreadable`; [`BoardReportedError`](#BoardReportedError): `board_reported_error`; [`LaneCallStillRunningError`](#LaneCallStillRunningError): `call_overran`, `lane_closed`
- 503: [`HardwareCommandRefusedError`](#HardwareCommandRefusedError): `not_connected`, `scope_disconnected`; [`ProtocolRunRefusedError`](#ProtocolRunRefusedError): `not_connected`; [`SessionClosingError`](#SessionClosingError): `session_closing`

<a id="ProtocolSizeAdvisory"></a>
## `lumascope.ProtocolSizeAdvisory`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.protocol_size_advisory`](#ScopeSession.protocol_size_advisory).

A protocol big enough that the user should be told before running it.

Carries the numbers alongside the sentence so a caller that wants to
render something other than the sentence -- REST, a log line -- does not
have to parse it back out.

**Fields**

- <a id="ProtocolSizeAdvisory.message"></a>`message`: `str` -- The advisory in words a person reads: the step count, the sizes or why there are none, and to check free disk.
- <a id="ProtocolSizeAdvisory.num_steps"></a>`num_steps`: `int` -- How many steps the protocol has.
- <a id="ProtocolSizeAdvisory.run_mb"></a>`run_mb`: `float | None` -- About how many megabytes a full run writes, every scan of it; None when `scan_mb` is.
- <a id="ProtocolSizeAdvisory.scan_mb"></a>`scan_mb`: `float | None` -- About how many megabytes one scan of the protocol writes; None when it cannot be sized (the camera's frame size or depth not known, or a video step with no rate to size it at).

<a id="Reach"></a>
## `lumascope.Reach`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`Server.reach`](#Server.reach).

How a client reaches a server: what the scope PC shows while it serves.

| Member | Summary |
|---|---|
| [`url`](#Reach.url) | The address a client calls the API at: it ends in the `/api/v1/` the routes are under, without the slash. |

**Fields**

- <a id="Reach.address"></a>`address`: `str` -- The address of this computer it is bound on.
- <a id="Reach.allowed_clients"></a>`allowed_clients`: `int` -- How many entries the allowlist holds; 0 admits every client.
- <a id="Reach.port"></a>`port`: `int` -- The port it is bound on.

<a id="Reach.url"></a>
### `Reach.url`

```python
url: str  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

The address a client calls the API at: it ends in the `/api/v1/` the routes are under, without the slash.

<a id="RecordingFinished"></a>
## `lumascope.RecordingFinished`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ManualRecordingController.start`](#ManualRecordingController.start).

What a manual recording's operation answers once it is done.

**Fields**

- <a id="RecordingFinished.end_reason"></a>`end_reason`: `RecordingEndReason | None` -- Why the recording stopped taking frames, the manifest's `end_reason`; None when the recording never got as far as recording.
- <a id="RecordingFinished.files"></a>`files`: `tuple[Path, ...]` -- Every file the recording wrote: its frames' TIFFs in frame order, or its MP4, then its manifest, then its hyperstack. A file not written is not named: a manifest or a hyperstack that failed is told on its own; an MP4 whose close failed is named, as it is the only copy of what was captured. Empty when nothing was written, or when the finish failed before the recording's result was read (`RecordingFinalizeError`).
- <a id="RecordingFinished.save_wait_s"></a>`save_wait_s`: `float | None` -- Seconds saving ran on after the recording ended; None when its backlog was discarded or it has no measured result.

<a id="Remedy"></a>
## `lumascope.Remedy`

A record ([`to_dict()`](#to_dict)).  
Held in: [`Notification.remedy`](#Notification.remedy), [`Outcome.remedy`](#Outcome.remedy), [`PartStatus.remedy`](#PartStatus.remedy).

The one action that answers an outcome, a refusal's or a fault's, offered to whoever met it.

Data, not a callable: what raises the outcome cannot reach the member
that answers it (a run's engine refuses; the Session recovers), and a
REST caller receives the remedy as data and sends its `member` back
(`ScopeSession.apply_remedy`), the one place a name becomes an action.
The offer's prompt is the outcome's own title and message, so its words
live in one place.

**Fields**

- <a id="Remedy.cancel_text"></a>`cancel_text`: `str` -- The words that decline it and leave things as they are.
- <a id="Remedy.confirm_text"></a>`confirm_text`: `str` -- The words that take the remedy, naming what it costs.
- <a id="Remedy.member"></a>`member`: `RemedyName` -- The remedy that answers the outcome, which the Session applies.

<a id="RunEnded"></a>
## `lumascope.RunEnded`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`RunEvents.run_ended`](#RunEvents.run_ended).

A `run_ended` event, sent once the run has let go of the scope and its outcome has settled.

**Fields**

- <a id="RunEnded.outcome"></a>`outcome`: `RunOutcome` -- How the run ended.
- <a id="RunEnded.protocol"></a>`protocol`: `Protocol` -- The copy of the protocol the run executed, a live object; the event stream leaves it out.
- <a id="RunEnded.run_dir"></a>`run_dir`: `pathlib.Path | None` -- The run's folder; None for a run that saved nothing.

<a id="RunEvents"></a>
## `lumascope.RunEvents`

In-process only: `files_written`, `frame_captured`, `run_ended`, `scan_ended`, `scan_started`, `step_started`, `video_progress`, callbacks a Python caller hands the run. A REST client hears their events as [Events](#events) says, most on the event stream.  
Taken by: [`ManualCaptureController.start_save_still`](#ManualCaptureController.start_save_still), [`ProtocolRunner.run_autofocus`](#ProtocolRunner.run_autofocus), [`ProtocolRunner.run_autofocus_all_steps`](#ProtocolRunner.run_autofocus_all_steps), [`ProtocolRunner.run_composite`](#ProtocolRunner.run_composite), [`ProtocolRunner.run_protocol`](#ProtocolRunner.run_protocol), [`ProtocolRunner.run_single_scan`](#ProtocolRunner.run_single_scan), [`ProtocolRunner.run_zstack`](#ProtocolRunner.run_zstack), [`ProtocolRunner.start_autofocus`](#ProtocolRunner.start_autofocus), [`ProtocolRunner.start_autofocus_all_steps`](#ProtocolRunner.start_autofocus_all_steps), [`ProtocolRunner.start_composite`](#ProtocolRunner.start_composite), [`ProtocolRunner.start_protocol`](#ProtocolRunner.start_protocol), [`ProtocolRunner.start_single_scan`](#ProtocolRunner.start_single_scan), [`ProtocolRunner.start_zstack`](#ProtocolRunner.start_zstack).

The handlers a run calls as it goes, each optional; a misspelled one raises `TypeError` here.

Every event but `frame_captured` arrives on the thread that sends it,
unless `on_ui_thread` is set: then through the process's UI dispatcher
(`ScopeSession.set_ui_dispatcher`), on a GUI host on its UI thread, and
with none set on the thread that sends it. The run carries the choice,
so a GUI's handlers run on its UI thread while a REST client's or a
script's run in the same process never waits on that thread. A handler's own
exception is reported once, as the exception it is, under the event's
name: a refusal stays a refusal and a fault a fault. During an unattended
run a `step_started` or `frame_captured` failure is logged, muted by
the run's scope, and a `run_ended` or `files_written` failure is
shown. No handler needs to guard itself.

Each handler field declares its event's record (`ScanStarted`, ...), whose
fields name the handler's arguments in order; a host that carries the
event elsewhere builds the record from them.

**Fields**

- <a id="RunEvents.files_written"></a>`files_written`: `Callable[[pathlib.Path | None, FilesOutcome], object] | None = None` -- `(run_dir, outcome)` once the run's last image write has landed: `outcome` is `FilesOutcome.WRITTEN`, or `INCOMPLETE` when some of its images are not on disk.
- <a id="RunEvents.frame_captured"></a>`frame_captured`: `Callable[[np.ndarray, int, int, str], object] | None = None` -- `(image, frames_summed, frame_significant_bits, channel)` for each captured frame whose write was handed to the run's writer, once it was: the frame as the file gets it (a sum when summing), read-only, and the channel it was taken for. Delivered on the run's own thread, which waits for it, so it must not block; a GUI renders and shows it.
- <a id="RunEvents.on_ui_thread"></a>`on_ui_thread`: `bool = False` -- Whether the handlers above but `frame_captured` run on the UI dispatcher's thread. A GUI sets it for handlers that draw; the default runs each on the sending thread.
- <a id="RunEvents.run_ended"></a>`run_ended`: `Callable[[RunOutcome, pathlib.Path | None, Protocol], object] | None = None` -- `(outcome, run_dir, protocol)` once the run has let go of the scope and its outcome has settled: for every run at the release, for a composite once its merge settles, which may be before or after its `files_written`. `run_dir` is None for a run that saved nothing.
- <a id="RunEvents.scan_ended"></a>`scan_ended`: `Callable[[int, int, float | None], object] | None = None` -- `(scan_index, scans_remaining, period_s)` as a scan ends, a stopped one included: how many remain after it.
- <a id="RunEvents.scan_started"></a>`scan_started`: `Callable[[int, int, float | None], object] | None = None` -- `(scan_index, scans_remaining, period_s)` as a scan begins: the scan's index from 0, how many scans remain with this one, and the run's period in seconds, None for a run of one scan.
- <a id="RunEvents.step_started"></a>`step_started`: `Callable[[int], object] | None = None` -- `(step_index)` as each step begins, step 0 included, the index read at the step.
- <a id="RunEvents.video_progress"></a>`video_progress`: `Callable[[VideoProgress], object] | None = None` -- `(progress)`, a `VideoProgress`, as a video step records and writes.

<a id="RunFiles"></a>
## `lumascope.RunFiles`

A record ([`to_dict()`](#to_dict)).  
Held in: [`Operation.files`](#Operation.files).

What became of one run's images, once its writes are done.

The run's batch's own account, read when it completed.

**Fields**

- <a id="RunFiles.not_written"></a>`not_written`: `int` -- How many images the run captured that are not on disk.
- <a id="RunFiles.not_written_reason"></a>`not_written_reason`: `str | None` -- Why some are not on disk, as a reason code: `write_batch_abandoned` (a recovery or a shutdown gave up on some writes), `write_batch_not_taken` (the writer never took some), or the first of `write_batch_save_failed`, `write_batch_disk_full` and `write_batch_video_unfinished` to happen. None when none is missing.
- <a id="RunFiles.outcome"></a>`outcome`: `FilesOutcome` -- `WRITTEN` when every image the run captured is on disk, `INCOMPLETE` when some are not.
- <a id="RunFiles.written"></a>`written`: `int` -- How many of the run's images landed on disk.

<a id="RunOutcome"></a>
## `lumascope.RunOutcome`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ProtocolRunner.run_autofocus`](#ProtocolRunner.run_autofocus), [`ProtocolRunner.run_autofocus_all_steps`](#ProtocolRunner.run_autofocus_all_steps), [`ProtocolRunner.run_composite`](#ProtocolRunner.run_composite), [`ProtocolRunner.run_protocol`](#ProtocolRunner.run_protocol), [`ProtocolRunner.run_single_scan`](#ProtocolRunner.run_single_scan), [`ProtocolRunner.run_zstack`](#ProtocolRunner.run_zstack), [`ProtocolRunner.start_autofocus`](#ProtocolRunner.start_autofocus), [`ProtocolRunner.start_autofocus_all_steps`](#ProtocolRunner.start_autofocus_all_steps), [`ProtocolRunner.start_composite`](#ProtocolRunner.start_composite), [`ProtocolRunner.start_protocol`](#ProtocolRunner.start_protocol), [`ProtocolRunner.start_single_scan`](#ProtocolRunner.start_single_scan), [`ProtocolRunner.start_zstack`](#ProtocolRunner.start_zstack), [`ScopeSession.last_run`](#ScopeSession.last_run).  
Held in: [`RunEnded.outcome`](#RunEnded.outcome), [`RunEvents.run_ended`](#RunEvents.run_ended).

How a run ended, and what it produced.

`status`, `reason`, `title` and `message` say how it ended;
`unconnected_parts` and `axes_without_position` say what a
disconnect or a lost position left. A composite's merge is
`artifact_path`, `merge_reason` and `merge_failure`; an
autofocus's result is `autofocus_z_um`, `autofocus_data_path` and
`focus_written`. Every run kind has every field, None or empty where
it does not apply, so a caller reads one shape.

**Fields**

- <a id="RunOutcome.artifact_path"></a>`artifact_path`: `pathlib.Path | None` -- The file the merge produced, where it landed; None when it produced none, and on every run that has no merge.
- <a id="RunOutcome.autofocus_data_path"></a>`autofocus_data_path`: `pathlib.Path | None` -- The autofocus characterization file, set only when its data was WRITTEN. None covers every run that asked for none, and every run that asked and got none -- a sweep that collected nothing, or one whose queued save an abort discarded. Never the folder: that is allocated before the sweep runs and exists even when nothing was written, which is the answer a caller must not be given.
- <a id="RunOutcome.autofocus_z_um"></a>`autofocus_z_um`: `float | None` -- The Z a standalone autofocus run chose as focus, where it left the stage; None when it chose none (a degenerate curve, an abort, an error), in which case the stage is back where the run found it. A standalone autofocus run that chose none ends 'failed' ('autofocus_failed', or 'autofocus_not_started' when its first window reached past Z's travel), unless its restore lost Z ('position_lost'); a Stop is a stop. Set only by a standalone autofocus run: a run that autofocuses at several steps has no one focus to report, and reads None.
- <a id="RunOutcome.axes_without_position"></a>`axes_without_position`: `dict[Axis, AxisState]` -- The axes found without a position when the run ended `'position_lost'`, each mapped to its `AxisState`; empty for every other reason.
- <a id="RunOutcome.captures"></a>`captures`: `CaptureTally | None` -- What the run captured of what it was asked for. None only for a run settled before its cleanup counted -- a run torn down by a shutdown before it ended.
- <a id="RunOutcome.cleanup_failures"></a>`cleanup_failures`: `tuple[str, ...] | None` -- The steps putting the scope back after the run that did not finish ('Restore LED states', 'Return to position', ...); empty when every one did, so the LEDs, camera settings and stage are as the run found them. None only for a run settled before its cleanup ran. A host's own display work at the run's end is its `run_ended` handler's, never a step here.
- <a id="RunOutcome.focus_failures"></a>`focus_failures`: `tuple[FocusFailure, ...]` -- Each step whose autofocus did not focus (no usable focus score, a window past Z's travel, a sweep that raised), once however many scans it did not focus in, in the order of the scan it first did not, then of the step: a capture protocol captured it at its fallback focus, an autofocus scan left its focus as it was. A scan run again that focuses the step clears that scan's failure. Empty when every autofocus focused, and for a run with none.
- <a id="RunOutcome.focus_written"></a>`focus_written`: `bool | None` -- Whether the focus the run found was saved where it was asked to save it: an autofocus scan's into the protocol the caller named, a standalone autofocus's as the focus of the channel it focused. None for a run asked to save no focus, which includes a standalone autofocus lent a diagnostic's claim. False when it was asked and saved none, and the protocol or the channel's focus is unchanged: the scan focused no step, or the protocol's steps changed during it (reported once, as 'Focus Not Saved'); the standalone autofocus chose no Z, or its save was refused (reported once, as the refusal).
- <a id="RunOutcome.merge_failure"></a>`merge_failure`: `str | None` -- The reason of the outcome the merge failed with (`'write_batch_timeout'`, ...), its own class's word, for `MERGE_ERROR` when it had one; None otherwise.
- <a id="RunOutcome.merge_reason"></a>`merge_reason`: `MergeReason | None` -- Why the merge produced no file. None on success and on every run that has no merge, so a caller can branch on artifact_path and still log one field.
- <a id="RunOutcome.message"></a>`message`: `str` -- The sentence a user reads.
- <a id="RunOutcome.reason"></a>`reason`: `RunEndReason` -- Why the run ended.
- <a id="RunOutcome.status"></a>`status`: `RunStatus` -- How the run ended.
- <a id="RunOutcome.title"></a>`title`: `str` -- A short heading for `message`.
- <a id="RunOutcome.unconnected_parts"></a>`unconnected_parts`: `tuple[Board, ...]` -- The boards found disconnected when the run ended `'camera_disconnected'` or `'hardware_disconnected'`, each by its `Board`; empty for every other reason.
- <a id="RunOutcome.video_save_wait_s"></a>`video_save_wait_s`: `float | None` -- Seconds the run's end waited for its video steps to finish saving, when every step finished having written every frame it kept; None when nothing was waited for, or when a step did not finish, was discarded or lost a frame.

<a id="RunProgress"></a>
## `lumascope.RunProgress`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`Operation.progress`](#Operation.progress).

Where one run has got, read in one hold of the run lock: every field is that run's.

**Fields**

- <a id="RunProgress.is_last_run"></a>`is_last_run`: `bool` -- The run is the engine's most recent, live or finished.
- <a id="RunProgress.is_live"></a>`is_live`: `bool` -- The run holds the scope: started and not yet torn down. False once its teardown has finished, while its `run_ended` may still be on its way, so a run can be not live and its operation not yet done.
- <a id="RunProgress.is_scanning"></a>`is_scanning`: `bool` -- A scan is running: from the start of its first step's move until it ends or fails. False between scans, and once the run is not live or has an ending (a Stop accepted, a failure).
- <a id="RunProgress.is_stopping"></a>`is_stopping`: `bool` -- Live, and a Stop of it accepted: True until its teardown finishes.
- <a id="RunProgress.next_scan_at"></a>`next_scan_at`: `datetime | None` -- When the run's schedule starts its next scan, local time with its offset, to the whole second; None when no scan is left to start after the one running, and once the run is not live or has an ending. Scans are a period apart start to start, the first anchored at its first capture. A past instant means at once: the scan before it ran past its period, or the run is about to start, or retry, its first scan. It names when the schedule fires however the wall clock is set meanwhile.
- <a id="RunProgress.num_steps"></a>`num_steps`: `int | None` -- The run's step count; None once it is not live.
- <a id="RunProgress.period_s"></a>`period_s`: `float | None` -- The run's scan period in seconds; None for a run of one scan, whatever its protocol's schedule, and once it is not live.
- <a id="RunProgress.run_dir"></a>`run_dir`: `Path | None` -- The run's folder; None for a run that saves nothing or never started.
- <a id="RunProgress.scans_remaining"></a>`scans_remaining`: `int | None` -- The scans still to run; None once it is not live.
- <a id="RunProgress.step_index"></a>`step_index`: `int | None` -- The step executing now, its row from 0; None once the run is not live.

<a id="SavedStill"></a>
## `lumascope.SavedStill`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ManualCaptureController.start_save_still`](#ManualCaptureController.start_save_still).

One file a still wrote, with the instrument's record of it.

Built at the capture from what the still read beside its grab, for
every format alike: a JPG embeds none of it, so the record is the one
place a JPG's channel, position and frame are stated.

**Fields**

- <a id="SavedStill.channel"></a>`channel`: `str` -- The channel it is named and set for.
- <a id="SavedStill.file"></a>`file`: `Path` -- The file written.
- <a id="SavedStill.objective_id"></a>`objective_id`: `str` -- The objective in the light path when it was taken.
- <a id="SavedStill.output_format"></a>`output_format`: `OutputFormat` -- The format it was saved in; never the hyperstack, which a single capture has no meaning for.
- <a id="SavedStill.record"></a>`record`: `FrameRecord` -- The instrument's account of the frame (`FrameRecord`); an overlay copy carries its frame's.
- <a id="SavedStill.significant_bits"></a>`significant_bits`: `int` -- The frame's depth as captured (12 for a 12-bit frame), or 8 for an overlay copy, the frame's 8-bit rendering. It is not the file's depth: a `SCALED` file stores the frame left-justified in 16 bits and its own record states 16; read the file's record to scale the file's values.
- <a id="SavedStill.statistics"></a>`statistics`: `ImageStatistics` -- The frame's values as captured, in counts at `significant_bits`; a `SCALED` file's values are these times 2 ** (16 - `significant_bits`).
- <a id="SavedStill.well_label"></a>`well_label`: `str | None` -- The well at that position; None off the plate's wells, on a plate with none, or at an unknown position.
- <a id="SavedStill.x_mm"></a>`x_mm`: `float | None` -- The X on the plate where it was taken, in mm; None when the axis had no reference.
- <a id="SavedStill.y_mm"></a>`y_mm`: `float | None` -- The Y on the plate, likewise.
- <a id="SavedStill.z_um"></a>`z_um`: `float | None` -- The focus position, in um, likewise.

<a id="ScanEnded"></a>
## `lumascope.ScanEnded`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`RunEvents.scan_ended`](#RunEvents.scan_ended).

A `scan_ended` event, sent as a scan ends, a stopped one included.

**Fields**

- <a id="ScanEnded.period_s"></a>`period_s`: `float | None` -- How often the run scans, in seconds; None for a run of one scan, whatever its protocol's schedule.
- <a id="ScanEnded.scan_index"></a>`scan_index`: `int` -- The index of the scan that ended, from 0.
- <a id="ScanEnded.scans_remaining"></a>`scans_remaining`: `int` -- How many scans remain after it.

<a id="ScanStarted"></a>
## `lumascope.ScanStarted`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`RunEvents.scan_started`](#RunEvents.scan_started).

A `scan_started` event, sent as a scan begins.

**Fields**

- <a id="ScanStarted.period_s"></a>`period_s`: `float | None` -- How often the run scans, in seconds; None for a run of one scan, whatever its protocol's schedule.
- <a id="ScanStarted.scan_index"></a>`scan_index`: `int` -- The scan's index, from 0.
- <a id="ScanStarted.scans_remaining"></a>`scans_remaining`: `int` -- How many scans remain, this one included.

<a id="ScopeCapabilities"></a>
## `lumascope.ScopeCapabilities`

A record ([`to_dict()`](#to_dict)).  
Held in: [`Lumascope.capabilities`](#Lumascope.capabilities).

What a scope has, read once when it is built; immutable.

A caller asks it rather than a model name: each field is the scope's
own answer, probed from its boards and camera at bring-up, or the
declared model's where a board did not answer. A collection is a
tuple.

**Fields**

- <a id="ScopeCapabilities.axes"></a>`axes`: `tuple[Axis, ...]` -- The axes this scope has: `('Z',)` for an LS820, `('X', 'Y', 'Z')` for an LS850, `('X', 'Y', 'Z', 'T')` for an LS850T, `()` with no motor board (an LS460, LS560 or LS620).
- <a id="ScopeCapabilities.camera_binning_sizes"></a>`camera_binning_sizes`: `tuple[int, ...]` -- The binning factors the camera offers; empty with no camera, or one that offers none.
- <a id="ScopeCapabilities.camera_firmware_version"></a>`camera_firmware_version`: `str | None` -- The firmware version the camera reports at connect, or None (a Classic's camera reports none).
- <a id="ScopeCapabilities.camera_gain_has_digital"></a>`camera_gain_has_digital`: `bool` -- True when the camera's profile documents a digital gain stage above its analog one; False with none, or with no camera.
- <a id="ScopeCapabilities.camera_has_clock_latch"></a>`camera_has_clock_latch`: `bool | None = False` -- True when the host can latch the camera's timestamp clock and read it, which maps the camera's clock onto the host's: each capture's `FrameRecord.clock_mapping`. False on a camera without a latch (IDS, a Classic's), or whose tick rate is unknown, as it is for a camera whose frames do not carry their start on that clock; its frames carry no mapping. None when the latch probe failed as the camera came up; its frames then carry no mapping either.
- <a id="ScopeCapabilities.camera_is_color"></a>`camera_is_color`: `bool = False` -- True when the camera delivers 3-channel color frames; False for a mono camera, as every shipped one is, and when the camera is unknown.
- <a id="ScopeCapabilities.camera_limits"></a>`camera_limits`: `CameraLimits | None` -- The frames the attached camera takes, read once at connect; None with no camera connected.
- <a id="ScopeCapabilities.camera_max_significant_bits"></a>`camera_max_significant_bits`: `int | None = None` -- The deepest depth the camera delivers over its pixel formats: 12 for a camera that offers Mono12, 8 for one that streams only 8 bits. None with no camera, or one whose formats are unknown. The depth of the frames it delivers now, which follows `set_image_mode`, is `imaging.significant_bits`.
- <a id="ScopeCapabilities.camera_model"></a>`camera_model`: `str | None` -- The model the camera reports at connect; None with no camera, or one that did not say.
- <a id="ScopeCapabilities.camera_pixel_formats"></a>`camera_pixel_formats`: `tuple[str, ...]` -- The pixel formats the camera offers (`'Mono8'`, `'Mono12'`, ...); empty with no camera.
- <a id="ScopeCapabilities.camera_reports_temperature"></a>`camera_reports_temperature`: `bool | None` -- True when the camera has a temperature sensor. Where it is False, `scope.diagnostics.read_camera_temperatures_degc` answers `{}`; where it is True an empty answer cannot happen, and a read that fails raises. None when the probe failed as the camera came up; the read is live, and answers as the camera does.
- <a id="ScopeCapabilities.camera_sdk_version"></a>`camera_sdk_version`: `str | None` -- The version of the camera vendor's SDK the camera is driven through, read at connect, which ties a measurement to the runtime that made it. None when the SDK does not say, for a camera driven without one (a Classic's, the simulator's), or no camera.
- <a id="ScopeCapabilities.camera_sensor"></a>`camera_sensor`: `str | None` -- The camera's sensor (`'Sony IMX334LLR-C'`), from its datasheet entry; None for a camera no entry describes, or no camera.
- <a id="ScopeCapabilities.camera_serial_number"></a>`camera_serial_number`: `str | None` -- The serial number the camera reports at connect, or None.
- <a id="ScopeCapabilities.camera_shutter"></a>`camera_shutter`: `CameraShutter | None` -- The sensor's shutter, from the same entry; None where `camera_sensor` is.
- <a id="ScopeCapabilities.camera_supports_auto_exposure"></a>`camera_supports_auto_exposure`: `bool` -- True when the camera has hardware auto-exposure.
- <a id="ScopeCapabilities.camera_supports_auto_gain"></a>`camera_supports_auto_gain`: `bool` -- True when the camera has hardware auto-gain.
- <a id="ScopeCapabilities.camera_supports_black_level"></a>`camera_supports_black_level`: `bool | None = False` -- True when the camera's black level can be set (`scope.camera.set_black_level`). The black level is read with `scope.camera.read_black_level` on any camera that reports one, settable or not (a Classic's reports its fixed Row Black Target). None when the probe failed as the camera came up: whether the camera has it is not known; a write, and the camera-state snapshot, probe the camera live.
- <a id="ScopeCapabilities.camera_supports_high_conversion_gain"></a>`camera_supports_high_conversion_gain`: `bool | None = False` -- True when the camera has a switchable sensor conversion gain (High: low read noise, narrow range; Low: wide range). None when the probe failed as the camera came up: whether the camera has it is not known, the saved setting is kept unapplied, and a write probes the camera live.
- <a id="ScopeCapabilities.camera_supports_line_noise_reduction"></a>`camera_supports_line_noise_reduction`: `bool | None = False` -- True when the camera has the line-noise-reduction filter, which smooths horizontal stripes. None when the probe failed as the camera came up: whether the camera has it is not known, the saved setting is kept unapplied, and a write probes the camera live.
- <a id="ScopeCapabilities.camera_timestamp_tick_hz"></a>`camera_timestamp_tick_hz`: `int | None` -- The rate of the camera's frame timestamp clock in Hz, or None for a camera whose frames carry no timestamp.
- <a id="ScopeCapabilities.frame_rules"></a>`frame_rules`: `Mapping[FrameValiditySource, FrameRule] = ...` -- For each frame-validity source, the frames a change of it waits before a frame counts, on every camera: the largest count the record measured for the source over the microscopes the camera was measured on, with the run and microscope in its `provenance`, else the shipped count with none. Read once at bring-up from the camera's timing record.
- <a id="ScopeCapabilities.has_firmware_stim"></a>`has_firmware_stim`: `bool = False` -- True when the LED firmware runs a stimulation pulse train itself (LED firmware 3.0.8 and later). Paced from the host, a pulse under about 20 ms is unreliable, since the USB bridge batches back-to-back writes; the firmware's train keeps its edges to under a microsecond.
- <a id="ScopeCapabilities.has_focus"></a>`has_focus`: `bool` -- True when `axes` holds Z.
- <a id="ScopeCapabilities.has_turret"></a>`has_turret`: `bool` -- Whether this scope has a turret: T in `axes` when the motor board came up, else the declared model's. A turret scope whose board did not come up has a turret in an unknown slot.
- <a id="ScopeCapabilities.has_xy_stage"></a>`has_xy_stage`: `bool` -- True when `axes` holds X and Y.
- <a id="ScopeCapabilities.led_addresses"></a>`led_addresses`: `tuple[int, ...] | None` -- The LED board addresses the installed board drives: 0 to 7 on an EL-0940's board, 0 to 3 on a Classic's; None when the scope came up without its LED board.
- <a id="ScopeCapabilities.led_channels"></a>`led_channels`: `tuple[str, ...]` -- The channels of this model that light an LED, from its identity, so a scope that came up without its LED board still names its model's LEDs.
- <a id="ScopeCapabilities.led_max_ma"></a>`led_max_ma`: `int | None` -- The most current, in mA, the connected LED board drives a channel at; None when the scope came up without its LED board.
- <a id="ScopeCapabilities.lens_focal_length_mm"></a>`lens_focal_length_mm`: `float | None` -- The tube lens focal length in mm, from the motor board's optics configuration, else the installation's model entry; with `sensor_pitch_um` and an objective's focal length it gives that objective's um per pixel. None when neither says; never a default.
- <a id="ScopeCapabilities.sensor_pitch_um"></a>`sensor_pitch_um`: `float | None` -- The camera sensor's pixel pitch in um, from the motor board's optics configuration, else the installation's model entry (a Classic), else the camera's own pitch; None when none says, and then the scope measures nothing (field of view, scale bar, plate coordinates). Never a default: a guessed pixel size is written into every image and cannot be told from a measured one.

<a id="ScopeModel"></a>
## `lumascope.ScopeModel`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`Lumascope.all_scope_models`](#Lumascope.all_scope_models).

One model of the installation's catalog (`scopes.json`'s `Models`), read once at bring-up.

**Fields**

- <a id="ScopeModel.channels"></a>`channels`: `tuple[ChannelRecord, ...]` -- The model's channel rows, resolved against the release's channel vocabulary and in its order: what a unit of the model has when its board carries no Channels block of its own.
- <a id="ScopeModel.filterset"></a>`filterset`: `str | None` -- The name of the model's filterset; None where the row names none.
- <a id="ScopeModel.has_focus"></a>`has_focus`: `bool` -- Whether the model is built with a focus drive (Z).
- <a id="ScopeModel.has_turret"></a>`has_turret`: `bool` -- Whether the model is built with an objective turret (T): the answer `ScopeCapabilities.has_turret` gives when the scope's motor board did not come up.
- <a id="ScopeModel.has_xy_stage"></a>`has_xy_stage`: `bool` -- Whether the model is built with an XY stage (X and Y).
- <a id="ScopeModel.id"></a>`id`: `str` -- The model's name, the key the operator selects and a board reports.
- <a id="ScopeModel.lens_focal_length_mm"></a>`lens_focal_length_mm`: `float | None` -- The tube lens's focal length, in mm, for a Classic model; None where the row declares none.
- <a id="ScopeModel.max_frame"></a>`max_frame`: `FrameSize | None` -- The largest frame, unbinned, of a model whose lens images less than its sensor; None where the row declares none.
- <a id="ScopeModel.sensor_pitch_um"></a>`sensor_pitch_um`: `float | None` -- The sensor's pixel pitch, in um, for a Classic model, whose optics no motorconfig carries; None where the row declares none.

<a id="SensorExposure"></a>
## `lumascope.SensorExposure`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`SimulationAPI.exposed_under`](#SimulationAPI.exposed_under).

What one simulated frame was exposed under: the settings the sensor
applied when its exposure started, which is what its pixels show.

A write reaches the camera's register at once -- the frame's chunk
reports the register -- but a frame already started comes out under the
settings it started with. This record is that difference made
readable: a frame's chunk can name the new gain while this names the
gain its pixels were made at.

**Fields**

- <a id="SensorExposure.black_level"></a>`black_level`: `float` -- The black level applied.
- <a id="SensorExposure.depth_of_field_um"></a>`depth_of_field_um`: `float | None` -- The objective's depth of field the frame was focused through; None when no objective is known.
- <a id="SensorExposure.exposure_ms"></a>`exposure_ms`: `float` -- The exposure applied.
- <a id="SensorExposure.frame_id"></a>`frame_id`: `int` -- The camera's frame counter, as the frame's `FrameID` chunk carries it.
- <a id="SensorExposure.gain_db"></a>`gain_db`: `float` -- The gain applied.
- <a id="SensorExposure.illumination_ma"></a>`illumination_ma`: `float` -- The LED current lighting the sample, summed over the lit addresses; 0 for an unlit field.
- <a id="SensorExposure.light"></a>`light`: `float` -- The light on the sample per second of exposure at unity gain: every lit channel's and the light from outside the scope; 0 for an unlit field. In the simulator's own scale: the exposure in s, times the gain as a factor, times this is the frame's brightness, 1.0 the specimen at its own gray levels.
- <a id="SensorExposure.outside_light_ma"></a>`outside_light_ma`: `float` -- The light from outside the scope on the sample, as the camera's reference LED lit at this current would make it; 0 when there is none (`SimulationAPI.light_outside`).
- <a id="SensorExposure.pixel_size_um"></a>`pixel_size_um`: `float | None` -- The objective's image scale the frame was drawn at, micrometers of stage per sensor pixel at binning 1; None when no objective or no optics are known, and the frame is drawn at the scene's nominal scale.
- <a id="SensorExposure.started_ticks"></a>`started_ticks`: `int` -- The camera's clock when the exposure started, as the frame's `Timestamp` chunk carries it.
- <a id="SensorExposure.x_um"></a>`x_um`: `float | None` -- The stage's X when the exposure started; None on a scope with no X axis.
- <a id="SensorExposure.y_um"></a>`y_um`: `float | None` -- The stage's Y, likewise.
- <a id="SensorExposure.z_end_um"></a>`z_end_um`: `float | None` -- Z when the exposure ended (the next frame's start); None until then, and on a scope with no focus axis.
- <a id="SensorExposure.z_um"></a>`z_um`: `float | None` -- Z when the exposure started; None on a scope with no focus axis.

<a id="Server"></a>
## `lumascope.Server`

Returned by: [`build_server`](#build_server).

A uvicorn server that closes its host's session before it stops.

`build_server` makes it, bound and configured, not yet serving, with
the host's close of the session to run inside the server's close; the
server never closes the session any other way. When
`run()` returns with `close_begun` false, the server stopped before
it served and the host shuts its session down itself.

| Member | Summary |
|---|---|
| [`close`](#Server.close) | Close the server and, through the host's shutdown, the session; return once it has stopped. |
| [`reach`](#Server.reach) | How a client reaches it: the address and port it is bound on, and whom it admits. |
| [`refuse_calls`](#Server.refuse_calls) | Refuse every member asked from now on (`session_closing`); the host's close follows. |
| [`run`](#Server.run) | Serve on this thread until the close: SIGINT, SIGTERM or `close()`. |

**Fields**

- <a id="Server.close_begun"></a>`close_begun`: `bool` -- Whether a close began: SIGINT, SIGTERM or `close()` while it served.
- <a id="Server.close_failed"></a>`close_failed`: `BaseException | None` -- What the host's shutdown raised, or None.

<a id="Server.close"></a>
### `Server.close`

```python
def close(self) -> bool
```

Marks: in-process.

Close the server and, through the host's shutdown, the session; return once it has stopped.

Called from any thread but the server's own.

**Returns**

True to the call that closed the session this way. False when this call closed nothing, and the host shuts its session down itself: the server is not serving (not started, its start failed, or it has stopped), it was still starting -- it is then told to stop, serves nothing, and is waited for -- or another close was running, which this call waited for.

**Raises**

- `ScopeDisconnectError`: The host's close is `session.shutdown` and a part of the scope did not shut down cleanly; raised once the server has stopped, and `close_failed` holds it too. A host's own close raises what it raises.

**Outcomes**

- [`ScopeDisconnectError`](#ScopeDisconnectError): `disconnect_failed`

<a id="Server.reach"></a>
### `Server.reach`

```python
reach: Reach  # property
```

Marks: in-process; reads (changes nothing).  
Raises nothing.

How a client reaches it: the address and port it is bound on, and whom it admits.

<a id="Server.refuse_calls"></a>
### `Server.refuse_calls`

```python
def refuse_calls(self) -> None
```

Marks: in-process.  
Raises nothing.

Refuse every member asked from now on (`session_closing`); the host's close follows.

A host that acts before its close begins -- the GUI takes back
control first -- calls this before it does, so no client's call
lands in between.

<a id="Server.run"></a>
### `Server.run`

```python
def run(self, sockets: list[socket.socket] | None = None) -> None
```

Marks: in-process.  
Raises nothing.

Serve on this thread until the close: SIGINT, SIGTERM or `close()`.

**Args**

- `sockets`: The sockets to serve on; None (the default) serves on the ones `build_server` bound.

<a id="SettingsChanged"></a>
## `lumascope.SettingsChanged`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`ScopeSession.add_settings_listener`](#ScopeSession.add_settings_listener).

Settings one write stored, told once the write has finished.

**Fields**

- <a id="SettingsChanged.paths"></a>`paths`: `tuple[str, ...]` -- The dotted paths stored, each once, in the order stored.

<a id="SettingsSetAside"></a>
## `lumascope.SettingsSetAside`

A record ([`to_dict()`](#to_dict)).  
Held in: [`BringUpRecord.settings_set_aside`](#BringUpRecord.settings_set_aside).

The user's settings file that could not be used, and why.

The app runs on the shipped template while this stands, and refuses to
save over the file until the person decides what happens to it.

**Fields**

- <a id="SettingsSetAside.message"></a>`message`: `str` -- Why it could not be used, in words a person reads.
- <a id="SettingsSetAside.path"></a>`path`: `pathlib.Path` -- The settings file (`current.json`) that was set aside, untouched.

<a id="ShownChannel"></a>
## `lumascope.ShownChannel`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.light_shown_channel`](#ScopeSession.light_shown_channel), [`ScopeSession.show_channel`](#ScopeSession.show_channel), [`ScopeSession.shown_channel`](#ScopeSession.shown_channel).  
Delivered by: [`ScopeSession.add_shown_channel_listener`](#ScopeSession.add_shown_channel_listener).

The channel the scope shows: the channel whose camera settings are on
the camera, and whether its LED is lit with every other one dark.

**Fields**

- <a id="ShownChannel.channel"></a>`channel`: `str` -- The channel's key name.
- <a id="ShownChannel.lit"></a>`lit`: `bool` -- Whether its LED reads lit in the LED store, whoever lit it. An LED whose last write went unanswered reads unknown there, and is not lit here; the `led` event carries its unknown state.

<a id="SimulatedCameraReadRefusal"></a>
## `lumascope.SimulatedCameraReadRefusal`

A record ([`to_dict()`](#to_dict)).  
Held in: [`SimulatedScope.refused_camera_reads`](#SimulatedScope.refused_camera_reads).

Camera reads of one setting that a simulated camera fails (`refuse_camera_read`).

**Fields**

- <a id="SimulatedCameraReadRefusal.answer"></a>`answer`: `CameraReadAnswer` -- How each failed read fails.
- <a id="SimulatedCameraReadRefusal.count"></a>`count`: `int = 1` -- How many reads in a row meet it, 1 or more.
- <a id="SimulatedCameraReadRefusal.node"></a>`node`: `CameraReadNode` -- The setting read.

<a id="SimulatedCameraWriteRefusal"></a>
## `lumascope.SimulatedCameraWriteRefusal`

A record ([`to_dict()`](#to_dict)).  
Held in: [`SimulatedScope.refused_camera_writes`](#SimulatedScope.refused_camera_writes).

Camera writes of one setting that a simulated camera refuses (`refuse_camera_write`).

**Fields**

- <a id="SimulatedCameraWriteRefusal.answer"></a>`answer`: `CameraWriteAnswer` -- What each refused write answers.
- <a id="SimulatedCameraWriteRefusal.count"></a>`count`: `int = 1` -- How many writes in a row meet it, 1 or more.
- <a id="SimulatedCameraWriteRefusal.node"></a>`node`: `CameraWriteNode` -- The setting written.

<a id="SimulatedModelAnswer"></a>
## `lumascope.SimulatedModelAnswer`

A record ([`to_dict()`](#to_dict)).  
Held in: [`SimulatedScope.model_answer`](#SimulatedScope.model_answer).

The model a simulated motor board names as its own (`answer_model`).

A record rather than the bare model, so that naming no model -- None --
is an answer a caller can ask for.

**Fields**

- <a id="SimulatedModelAnswer.model"></a>`model`: `str | None` -- The model the board names, or None for none.

<a id="SimulatedScope"></a>
## `lumascope.SimulatedScope`

A record ([`to_dict()`](#to_dict)).  
Taken by: [`ScopeSession.create`](#ScopeSession.create).

The scope a simulated session is built as, and what it shows from bring-up on.

Handed to `ScopeSession.create(simulate=True, simulated=...)`, which
builds the scope from it and arms each fault before bring-up, so what
bring-up does with a fault is what a caller sees. Each part's default
is the declared scope with no fault. A fault is refused where the
`scope.simulation` member that injects it later refuses it. A field
given a value of another type than it declares -- a string where a
bool or a record goes -- is not built: `ArgumentTypeRefusedError`
`'wrong_argument_type'`, naming the field, in the words a member's
argument of another type is refused in.

**Fields**

- <a id="SimulatedScope.camera_present"></a>`camera_present`: `bool = True` -- Whether the camera is on the bus at bring-up. False is a camera unplugged for the session: bring-up finds none, as it finds none on a real scope, and every camera command is refused `not_connected`. On a model simulated with an FX2 the camera is the FX2, so its LED board is missing with it. True is the camera there.
- <a id="SimulatedScope.camera_stall"></a>`camera_stall`: `SimulatedStall | None = None` -- A stall for the simulated camera's stream, so the scope shows a stream that stops delivering; the simulated camera's alone. None stalls nothing.
- <a id="SimulatedScope.camera_supports_high_conversion_gain"></a>`camera_supports_high_conversion_gain`: `bool = False` -- Whether the scope's camera has a switchable conversion gain, as an IDS on firmware 3.95 does, so the Advanced Settings toggle and a run in each mode are shown without one; the simulated camera's alone. False is the stock dart, which has none.
- <a id="SimulatedScope.camera_usb_bindings"></a>`camera_usb_bindings`: `tuple[SimulatedUsbBinding, ...] = ()` -- The drivers Windows has the simulated FX2's USB identities on at bring-up (`bind_camera_usb_driver`), so bring-up meets a Classic on no driver, on another package, or on LumaViewPro's and not started; a model simulated with an FX2 alone. Empty is LumaViewPro's driver, started, on both.
- <a id="SimulatedScope.drift"></a>`drift`: `bool = False` -- Whether the slide drifts a pixel around a circle, a step a frame, so a running stream looks alive on a display. Both simulated cameras take it. False is a still slide, as a bench holds one: two frames made under the same settings at the same stage position are the same picture, which a measurement of what a change does to the frames needs. The GUI simulator asks for it; nothing else does.
- <a id="SimulatedScope.file_stall"></a>`file_stall`: `SimulatedStall | None = None` -- A stall for the session's file lane, so the scope shows a save drive that stops answering: `after_s` seconds after bring-up the lane's worker is held for `for_s` seconds. None stalls nothing.
- <a id="SimulatedScope.focal_spread_um"></a>`focal_spread_um`: `float = 0.0` -- How far the simulated sample's focus may lie from where bring-up places the stage, drawn once per session, so every session needs a real autofocus; the simulated camera's alone. 0 puts the sample in focus there. Not a finite number of 0 or more, the record is not built: `ArgumentRefusedError` `'not_a_number'` or `'fault_bound'`, naming `focal_spread_um`.
- <a id="SimulatedScope.model"></a>`model`: `str | None = None` -- The model the simulated scope is, when it is not the one the settings declare: a stored file that disagrees with the scope attached, which bring-up settles by the scope's answer. A model with no motor board (LS460, LS560, LS620) has nothing that answers, so it runs as the declared model and its motor controller is told not found, as on the bench; declare it in the settings to run it as itself. None is the declared model. With a `unit_config` it picks the LED board and the camera only; the motor board is the unit's.
- <a id="SimulatedScope.model_answer"></a>`model_answer`: `SimulatedModelAnswer | None = None` -- The model the simulated motor board names as its own at bring-up, whatever it was built as (`answer_model`), until the scope's faults are cleared; the fast motor board's alone. None arms no answer.
- <a id="SimulatedScope.refused_camera_reads"></a>`refused_camera_reads`: `tuple[SimulatedCameraReadRefusal, ...] = ()` -- Camera reads the simulated camera fails from bring-up on (`refuse_camera_read`, each in turn), so bring-up's own reads meet them; not on the FX2. Empty fails none.
- <a id="SimulatedScope.refused_camera_writes"></a>`refused_camera_writes`: `tuple[SimulatedCameraWriteRefusal, ...] = ()` -- Camera writes the simulated camera refuses from bring-up on (`refuse_camera_write`, each in turn), so bring-up's own writes meet them; not on the FX2. Empty refuses none.
- <a id="SimulatedScope.refused_stream_starts"></a>`refused_stream_starts`: `int = 0` -- How many of the camera's stream starts it refuses from bring-up on (`refuse_stream_start`), so bring-up's own start is refused. 0 refuses none.
- <a id="SimulatedScope.ronchi_lines_per_mm"></a>`ronchi_lines_per_mm`: `float | None = None` -- The Ronchi ruling's pitch, in lines per mm, given only with `slide` `Slide.RONCHI`. None is the bench's 40. A pitch the objective cannot resolve is drawn, not refused: its bars blur together, as on the bench. Given with the cells, or not a positive finite number, the record is not built: `ArgumentRefusedError` `'fault_bound'` or `'not_a_number'`, naming `ronchi_lines_per_mm`.
- <a id="SimulatedScope.slide"></a>`slide`: `Slide = Slide.CELLS` -- The slide on the stage, which the scope's camera images for the session: the cell specimen; a Ronchi ruling, the target the bench measures a camera's move count on; or a set of pictures, one per channel, which the manual's walks show in the live view. Either simulated camera takes it. The cell specimen is the default.
- <a id="SimulatedScope.slide_images"></a>`slide_images`: `str | None = None` -- The folder of pictures, given only with `slide` `Slide.IMAGES`, and required with it: every file in it a picture (a JPG) named for its channel's key (`BF.jpg`, `Ex488.jpg`); a hidden file is passed over. A lit channel shows its own picture filling the frame, wherever the stage stands and whatever the objective, at its own levels at the channel's shipped settings on the 20x on the simulated camera (the simulated FX2 shows it brighter, as it shows the cells brighter at the same settings); a lit channel with no picture shows black. The pictures are read as the record is built, and it is not built when the folder is not one, holds no picture, or holds a file that does not decode (`ArgumentRefusedError` `'fault_bound'`, naming `slide_images`), or one named for no channel of the release (`'channel_unknown'`, naming the file).
- <a id="SimulatedScope.unidentified_usb_devices"></a>`unidentified_usb_devices`: `int = 0` -- How many devices whose descriptor Windows could not read are on the simulated bus (Device Manager's "Unknown USB Device", problem code 43), so the USB census meets them. A whole number, 0 or more; a negative one is refused `ArgumentRefusedError` `'fault_bound'` as the record is built. 0 is none.
- <a id="SimulatedScope.unit_config"></a>`unit_config`: `Mapping[str, BoardConfigValue] | None = None` -- A unit's own motorconfig.json, as its board's CONFIG answers it, which the simulated motor firmware boots: the scope comes up as that unit does, under the name its board reports, on the axes the config marks present, with its optics, scale and turret positions, and the channels bring-up resolves for it (an OEM unit's own name has the stock optics module's, unless the config carries a `Channels` block). Only the simulated motor firmware runs it: the `firmware` and `realistic` simulator tiers, on a model with an EL-0940 motor board. None boots the model's own board.

<a id="SimulatedStall"></a>
## `lumascope.SimulatedStall`

A record ([`to_dict()`](#to_dict)).  
Held in: [`SimulatedScope.camera_stall`](#SimulatedScope.camera_stall), [`SimulatedScope.file_stall`](#SimulatedScope.file_stall).

When a simulated camera's stream stalls, and for how long.

A stall is a stretch in which the camera stays connected and grabbing
and no frame arrives -- what a real camera's link or grab loop can fall
into without the device being removed. Built where it is asked for (a
launch argument, a test), so a stall that cannot happen is refused there.

**Raises**

- `ValueError`: `after_s` is negative or `for_s` is not positive, either NaN included.

**Fields**

- <a id="SimulatedStall.after_s"></a>`after_s`: `float` -- Seconds from the moment it is applied until the stall begins.
- <a id="SimulatedStall.for_s"></a>`for_s`: `float` -- How long the stall lasts, in seconds.

<a id="SimulatedUsbBinding"></a>
## `lumascope.SimulatedUsbBinding`

A record ([`to_dict()`](#to_dict)).  
Held in: [`SimulatedScope.camera_usb_bindings`](#SimulatedScope.camera_usb_bindings).

The driver Windows binds a USB identity of the simulated FX2 to (`bind_camera_usb_driver`).

**Fields**

- <a id="SimulatedUsbBinding.hardware_id"></a>`hardware_id`: `str` -- `USB\VID_04B4&PID_8613` (the bootloader) or `USB\VID_04B4&PID_EA17` (the running firmware); any other is refused `ArgumentRefusedError` `'fault_unknown'` as the record is built.
- <a id="SimulatedUsbBinding.problem_code"></a>`problem_code`: `int | None` -- Device Manager's problem code on the device, as Windows gives it: 28 on no driver, 31 for a driver it could not load; None for a driver it started.
- <a id="SimulatedUsbBinding.service"></a>`service`: `str | None` -- The driver's service, as Windows names it (`'libusbK'`); None for no driver. `'WinUSB'` stands for LumaViewPro's package, any other for another package's.

<a id="SizeSliderStops"></a>
## `lumascope.SizeSliderStops`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CellCountSizeScale.area`](#CellCountSizeScale.area), [`CellCountSizeScale.perimeter`](#CellCountSizeScale.perimeter).

What a size slider's positions stand for: between two stops, a size in proportion.

| Member | Summary |
|---|---|
| [`positions_of`](#SizeSliderStops.positions_of) | The slider positions that show two sizes. |
| [`size_at`](#SizeSliderStops.size_at) | The sizes a slider's two positions stand for. |

**Fields**

- <a id="SizeSliderStops.positions"></a>`positions`: `tuple[float, ...]` -- The slider positions of the stops, ascending.
- <a id="SizeSliderStops.reach"></a>`reach`: `float` -- The largest size the image can hold; the slider goes no further than its position.
- <a id="SizeSliderStops.sizes"></a>`sizes`: `tuple[float, ...]` -- The size each stop stands for, in um (square um for an area), or in pixels when the image has no scale.

<a id="SizeSliderStops.positions_of"></a>
### `SizeSliderStops.positions_of`

```python
def positions_of(self, sizes: tuple[float, float]) -> tuple[float, float]
```

Marks: in-process; reads (changes nothing).

The slider positions that show two sizes.

**Args**

- `sizes`: The low and high sizes, in the stops' unit; a size beyond the first or last stop is shown at that stop's position.

**Raises**

- `ArgumentRefusedError`: `'wrong_kind'`, `sizes` is not two numbers; `'not_a_number'`, one of them is NaN.

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `wrong_kind`, `not_a_number`

<a id="SizeSliderStops.size_at"></a>
### `SizeSliderStops.size_at`

```python
def size_at(self, positions: tuple[float, float]) -> tuple[float, float]
```

Marks: in-process; reads (changes nothing).

The sizes a slider's two positions stand for.

**Args**

- `positions`: The slider's low and high positions; a position beyond the first or last stop stands for that stop's size.

**Raises**

- `ArgumentRefusedError`: `'wrong_kind'`, `positions` is not two numbers; `'not_a_number'`, one of them is NaN.

**Outcomes**

- [`ArgumentRefusedError`](#ArgumentRefusedError): `wrong_kind`, `not_a_number`

<a id="SkippedBuild"></a>
## `lumascope.SkippedBuild`

A record ([`to_dict()`](#to_dict)).  
Held in: [`BuildsResult.skipped`](#BuildsResult.skipped).

A build `build` was asked for that had nothing to do in the folder.

**Fields**

- <a id="SkippedBuild.message"></a>`message`: `str` -- Why, in the build's own words.
- <a id="SkippedBuild.operation"></a>`operation`: `PostProcessingOperation` -- The build.

<a id="SlowCameraStop"></a>
## `lumascope.SlowCameraStop`

A record ([`to_dict()`](#to_dict)).  
Held in: [`Status.slow_camera_stop`](#Status.slow_camera_stop).

The camera's slowest stop this session, told because it outlasted every exposure the camera takes.

The stream check tells it once a session as `CameraStopStalledNotice`,
the first time the driver's longest stop outlasts the camera's maximum
exposure by 5 s.

**Fields**

- <a id="SlowCameraStop.resets_at_connect"></a>`resets_at_connect`: `bool` -- Whether LumaViewPro resets the camera when it connects to it, so a restart clears what a stall left.
- <a id="SlowCameraStop.stop_s"></a>`stop_s`: `float` -- How long the stop took.

<a id="StageDistance"></a>
## `lumascope.StageDistance`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`RuntimeState.frame_point_distance`](#RuntimeState.frame_point_distance).

A distance the stage moves on X and Y, in micrometers.

**Fields**

- <a id="StageDistance.dx_um"></a>`dx_um`: `float` -- The distance on X, in micrometers; positive is +X.
- <a id="StageDistance.dy_um"></a>`dy_um`: `float` -- The distance on Y, in micrometers; positive is +Y.

<a id="StageOffset"></a>
## `lumascope.StageOffset`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`RuntimeState.stage_offset`](#RuntimeState.stage_offset).  
Taken by: [`RuntimeState.plate_to_stage`](#RuntimeState.plate_to_stage), [`RuntimeState.stage_to_plate`](#RuntimeState.stage_to_plate).

Where the plate is mounted on the stage, in um: the offset the two conversions apply.

**Fields**

- <a id="StageOffset.x_um"></a>`x_um`: `float` -- The mount's offset on X, in um, added to a stage X when it is converted to a plate X.
- <a id="StageOffset.y_um"></a>`y_um`: `float` -- The mount's offset on Y, in um, added to a stage Y when it is converted to a plate Y.

<a id="StagePosition"></a>
## `lumascope.StagePosition`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`RuntimeState.plate_to_stage`](#RuntimeState.plate_to_stage).

A stage X/Y position, in um.

**Fields**

- <a id="StagePosition.x_um"></a>`x_um`: `float` -- The stage X, in um.
- <a id="StagePosition.y_um"></a>`y_um`: `float` -- The stage Y, in um.

<a id="Status"></a>
## `lumascope.Status`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.status`](#ScopeSession.status).  
Delivered by: [`ScopeSession.add_status_listener`](#ScopeSession.add_status_listener).

What the scope is doing, in one read, for a client that has just connected.

`ScopeSession.status` reads it now; the event stream's `status`
event carries it as read at a run-state edge. Each field is read from
its owner, one after another rather than under one lock, so two fields
can describe slightly different moments: an axis can read HOMING in
`axes` a moment before the home appears in `live_work`.

**Fields**

- <a id="Status.axes"></a>`axes`: `dict[StageAxis, AxisPosition]` -- Each stage axis's state and position, None where the position is not known (`MotionAPI.axis_positions`): X, Y and Z, in um. Moving now: an axis whose state is `moving` or `homing`, or `turret` in either.
- <a id="Status.camera_streaming"></a>`camera_streaming`: `bool | None` -- Whether the camera is grabbing frames, asked of the camera itself (`ImagingAPI.read_streaming`); None when the camera did not answer, the failure reported in the log at each ask.
- <a id="Status.control"></a>`control`: `ControlSession | None` -- The control session held, None when none is (`ScopeSession.control`).
- <a id="Status.host_reading"></a>`host_reading`: `HostReading | None` -- This PC's resources as read over the session's startup (`ScopeSession.host_reading`); None until the startup motion has ended.
- <a id="Status.live_work"></a>`live_work`: `LiveWork` -- Everything the session is still doing (`ScopeSession.live_work`).
- <a id="Status.lock"></a>`lock`: `ControlsLock` -- Which of a person's controls the Session locks, and why (`ScopeSession.controls_lock`): its editing policy, not a refusal.
- <a id="Status.run_refused"></a>`run_refused`: `ProtocolRunRefusedError | None` -- The refusal a run's start would give now for the scope's state alone, None when the state refuses none. None does not promise a run starts: the protocol, an axis's position, the camera feed and the interlocks are judged when the run is asked.
- <a id="Status.simulator_tier"></a>`simulator_tier`: `SimulatorTier | None` -- The tier the simulated scope runs on: the `simulator_tier` setting's, or `fast` where this computer has no MicroPython runtime for it, told then as `SimulatorTierFallbackNotice`. None on a real scope.
- <a id="Status.slow_camera_stop"></a>`slow_camera_stop`: `SlowCameraStop | None` -- The camera's slow stop (`SlowCameraStop`): the first stop this session that outlasted the camera's maximum exposure by 5 s, told then as `CameraStopStalledNotice`. None until one is told.
- <a id="Status.something_to_stop"></a>`something_to_stop`: `bool` -- Whether a press of STOP has anything to stop (`ScopeSession.something_to_stop`). A `status` event's is as of its run-state edge, as its `axes` are; to follow moves, watch the position and turret events.
- <a id="Status.turret"></a>`turret`: `TurretStatus | None` -- The turret's state and slot (`MotionAPI.turret_status`), None on a scope with no turret; `moving` or `homing` while it turns.

<a id="StepFrames"></a>
## `lumascope.StepFrames`

A record ([`to_dict()`](#to_dict)).  
Held in: [`CaptureTally.dark`](#CaptureTally.dark), [`CaptureTally.saturated`](#CaptureTally.saturated).

One step's captures of one kind in a run: its blown frames, or its dark ones.

**Fields**

- <a id="StepFrames.count"></a>`count`: `int` -- How many of the step's captures were of the kind, one a scan at most.
- <a id="StepFrames.first_scan_index"></a>`first_scan_index`: `int` -- The first scan with one, counting from 0.
- <a id="StepFrames.step_index"></a>`step_index`: `int` -- The step's row in the protocol, counting from 0.
- <a id="StepFrames.step_name"></a>`step_name`: `str` -- The step's name, as the protocol has it.

<a id="StepRecord"></a>
## `lumascope.StepRecord`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`Protocol.step_records`](#Protocol.step_records).

One step of a protocol, a field per column of its steps table.

**Fields**

- <a id="StepRecord.acquire"></a>`acquire`: `AcquireMode` -- What the step captures.
- <a id="StepRecord.auto_gain"></a>`auto_gain`: `bool` -- The camera's auto-gain is on for the step.
- <a id="StepRecord.auto_named"></a>`auto_named`: `bool` -- The name is rendered from the step's fields.
- <a id="StepRecord.autofocus"></a>`autofocus`: `bool` -- The step is autofocused before its capture.
- <a id="StepRecord.channel"></a>`channel`: `str` -- The channel the step captures.
- <a id="StepRecord.channel_group_id"></a>`channel_group_id`: `int | None` -- The steps captured together as one composite share it; None for a step recorded before groups were.
- <a id="StepRecord.custom_step"></a>`custom_step`: `bool` -- The step was made at a position of the caller's, not at a well of the plate.
- <a id="StepRecord.exposure_ms"></a>`exposure_ms`: `float` -- The camera exposure, in ms.
- <a id="StepRecord.false_color"></a>`false_color`: `bool` -- The channel's image is false-colored.
- <a id="StepRecord.frames_summed"></a>`frames_summed`: `int` -- How many frames the capture sums.
- <a id="StepRecord.gain_db"></a>`gain_db`: `float` -- The camera gain, in dB.
- <a id="StepRecord.illumination_ma"></a>`illumination_ma`: `float` -- The LED current, in mA.
- <a id="StepRecord.label"></a>`label`: `str` -- The caller's label for the step; '' for none.
- <a id="StepRecord.name"></a>`name`: `str` -- The step's name, rendered from its other fields.
- <a id="StepRecord.objective_id"></a>`objective_id`: `str` -- The objective's catalog key.
- <a id="StepRecord.tile"></a>`tile`: `str` -- The step's tile in its grid; '' for no tile.
- <a id="StepRecord.tile_group_id"></a>`tile_group_id`: `int | None` -- The tile grid the step is one tile of; None for none.
- <a id="StepRecord.turret_slot"></a>`turret_slot`: `int | None` -- The turret slot the step uses; None for none.
- <a id="StepRecord.video_config"></a>`video_config`: `VideoConfig | None` -- What the step records as video; None where the step carries no video config.
- <a id="StepRecord.well_label"></a>`well_label`: `str | None` -- The plate's label for the well; None for a step made at a position of the caller's.
- <a id="StepRecord.x_mm"></a>`x_mm`: `float | None` -- X in mm on the protocol's plate; None where the step has no position on X.
- <a id="StepRecord.y_mm"></a>`y_mm`: `float | None` -- Y in mm on the protocol's plate; None as for X.
- <a id="StepRecord.z_slice"></a>`z_slice`: `int | None` -- The step's slice in its z-stack; None for none.
- <a id="StepRecord.z_stack_group_id"></a>`z_stack_group_id`: `int | None` -- The z-stack the step is one slice of; None for none.
- <a id="StepRecord.z_stack_offset_um"></a>`z_stack_offset_um`: `float` -- The slice's distance in um from its channel's reference slice in its z-stack, the slice built at the focus the stack was built around; 0 for a step in no z-stack.
- <a id="StepRecord.z_um"></a>`z_um`: `float | None` -- Z in um; None as for X.

<a id="StepStarted"></a>
## `lumascope.StepStarted`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`RunEvents.step_started`](#RunEvents.step_started).

A `step_started` event, sent as each step begins, step 0 included.

**Fields**

- <a id="StepStarted.step_index"></a>`step_index`: `int` -- The index of the step beginning, from 0.

<a id="Stitch"></a>
## `lumascope.Stitch`

A record ([`to_dict()`](#to_dict)).  
Taken by: [`PostProcessingAPI.build`](#PostProcessingAPI.build), [`PostProcessingAPI.start_build`](#PostProcessingAPI.start_build).

A stitch, as `build` takes it: each tiled scan to one mosaic.

**Fields**

- <a id="Stitch.mode"></a>`mode`: `StitchMode = StitchMode.QUALITY` -- How the tiles are registered.

<a id="Substitution"></a>
## `lumascope.Substitution`

A record ([`to_dict()`](#to_dict)).  
Held in: [`BringUpRecord.substitutions`](#BringUpRecord.substitutions).

A saved setting the camera could not take, and what bring-up used instead.

What becomes of the saved value is the setting's own rule, not this
record's: the record says what was saved and what ran. The binning the
camera delivered at is stored in the saved binning's place, with the
frame it belongs to, and a saved frame the camera cannot run is stored
refitted, as `CameraAPI.set_frame_size` would fit it; the saved image
mode stays saved.

**Fields**

- <a id="Substitution.saved"></a>`saved`: `SettingValue` -- The value the settings held: the binning factor, the frame's (width, height) in pixels, or True for a feature.
- <a id="Substitution.setting"></a>`setting`: `str` -- What was substituted: `'binning'`, `'frame'`, or the settings path of a camera feature the camera lacks (`'camera.high_conversion_gain'`, `'camera.line_noise_reduction'`).
- <a id="Substitution.used"></a>`used`: `SettingValue` -- The value bring-up ran with in its place: the camera's binning factor, the fitted frame's (width, height), or False.

<a id="SumProgress"></a>
## `lumascope.SumProgress`

A record ([`to_dict()`](#to_dict)).  
Handed to a callback of: [`ScopeSession.capture_still`](#ScopeSession.capture_still).

How far a sum has got: handed to `sum_iteration_callback` after each frame it keeps.

**Fields**

- <a id="SumProgress.kept"></a>`kept`: `int` -- The frames kept so far, from 1. A change that lands while the sum is taken (a gain, a light, a move) starts the sum again, and `kept` again from 1, so it never runs past `of`.
- <a id="SumProgress.of"></a>`of`: `int` -- The frames the sum takes.

<a id="SupportReportSaved"></a>
## `lumascope.SupportReportSaved`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.make_logs_zip`](#ScopeSession.make_logs_zip), [`ScopeSession.make_support_report`](#ScopeSession.make_support_report), [`ScopeSession.start_make_logs_zip`](#ScopeSession.start_make_logs_zip), [`ScopeSession.start_make_support_report`](#ScopeSession.start_make_support_report).

A support report or logs zip that was saved, and the words that say where.

| Member | Summary |
|---|---|
| [`message`](#SupportReportSaved.message) | Where the ZIP is and where to send it; the folder is the one it was written to. |
| [`title`](#SupportReportSaved.title) | The title the saved report's notice is shown under. |

**Fields**

- <a id="SupportReportSaved.path"></a>`path`: `Path` -- The ZIP.
- <a id="SupportReportSaved.report"></a>`report`: `SupportReportKind` -- Which ZIP it is.

<a id="SupportReportSaved.message"></a>
### `SupportReportSaved.message`

```python
message: str  # property
```

Marks: reads (changes nothing).  
Raises nothing.

Where the ZIP is and where to send it; the folder is the one it was written to.

<a id="SupportReportSaved.title"></a>
### `SupportReportSaved.title`

```python
title: str  # property
```

Marks: reads (changes nothing).  
Raises nothing.

The title the saved report's notice is shown under.

<a id="TilingConfig"></a>
## `lumascope.TilingConfig`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.tiling_config`](#ScopeSession.tiling_config).

The tiling grids an installation offers.

**Fields**

- <a id="TilingConfig.available"></a>`available`: `tuple[str, ...]` -- Each grid's label (`'3x3'`), as `ScopeSession.new_protocol` and `ScopeSession.apply_tiling` accept it; `'1x1'` is no tiling.
- <a id="TilingConfig.default"></a>`default`: `str` -- The grid to preselect, one of `available`.

<a id="TurretChanged"></a>
## `lumascope.TurretChanged`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`MotionAPI.add_turret_listener`](#MotionAPI.add_turret_listener).

A turret event: its state and slot as `turret_status` answers.

**Fields**

- <a id="TurretChanged.at"></a>`at`: `TurretStatus` -- The turret's state and slot after the change.

<a id="TurretSlotQuestion"></a>
## `lumascope.TurretSlotQuestion`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.turret_slot_questions`](#ScopeSession.turret_slot_questions).

Which turret slot some steps of a protocol mean: what to ask the person.

Returned by `ScopeSession.turret_slot_questions`, one per objective
whose steps cannot say which slot they mean: the objective is in two
or more slots and the steps recorded none (a protocol from before steps
recorded their slot), or the slot a step recorded now holds another
objective. The answer goes back through
`ScopeSession.point_steps_at_turret_slot`; until then a run and going
to one of these steps are refused.

**Fields**

- <a id="TurretSlotQuestion.choices"></a>`choices`: `tuple[int, ...]` -- The slots that hold `objective_id` now, ascending.
- <a id="TurretSlotQuestion.objective_id"></a>`objective_id`: `str` -- The objective the steps name.
- <a id="TurretSlotQuestion.reassigned_step_indexes"></a>`reassigned_step_indexes`: `tuple[int, ...]` -- Those of `step_indexes` whose recorded slot now holds another objective; the others recorded no slot.
- <a id="TurretSlotQuestion.step_indexes"></a>`step_indexes`: `tuple[int, ...]` -- The indexes of the steps the answer points at, ascending.

<a id="TurretStatus"></a>
## `lumascope.TurretStatus`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`MotionAPI.turret_status`](#MotionAPI.turret_status).  
Held in: [`Status.turret`](#Status.turret), [`TurretChanged.at`](#TurretChanged.at).  
Handed to a callback of: [`MotionAPI.add_turret_listener`](#MotionAPI.add_turret_listener), [`MotionAPI.remove_turret_listener`](#MotionAPI.remove_turret_listener).

The turret's state and the slot in the light path, read together.

**Fields**

- <a id="TurretStatus.slot"></a>`slot`: `int | None` -- The slot the last turret command left the turret in. None before the first, while one is in flight, after one failed, and whenever the turret's position is lost (`MotionAPI.turret_status`).
- <a id="TurretStatus.state"></a>`state`: `AxisState` -- The turret's `AxisState`, which the slot alone cannot say: homing, moving or unknown.

<a id="UIRegistry"></a>
## `lumascope.UIRegistry`

Held in: [`PluginRegistry.ui`](#PluginRegistry.ui).

Plugins that add widgets at the window's mount points.

| Member | Summary |
|---|---|
| [`register`](#UIRegistry.register) | Add a widget at a mount point. |

<a id="UIRegistry.register"></a>
### `UIRegistry.register`

```python
def register(
    self,
    spec: PluginSpec,
    mount_point: UIMountPoint,
    builder: Callable[[], object],
) -> None
```

Marks: in-process.

Add a widget at a mount point.

**Args**

- `spec`: The plugin.
- `mount_point`: Where the widget is attached.
- `builder`: Takes no arguments and answers the widget. The host calls it at attach time, once the window's widget tree exists, not at registration.

**Raises**

- `PluginRegistrationError`: `'name_taken'`, the namespace already holds a plugin of that name.

**Outcomes**

- [`PluginRegistrationError`](#PluginRegistrationError): `name_taken`

<a id="UiDispatcher"></a>
## `lumascope.UiDispatcher`

In-process only: `schedule`, `thread` have no wire form.  
Taken by: [`ScopeSession.set_ui_dispatcher`](#ScopeSession.set_ui_dispatcher).

How the GUI delivers a callback, and the thread it delivers on.

One value, so the thread can never be stale for the dispatcher beside
it: a wait on that thread for something only a later delivery there can
do would never return, and a run's waits refuse it.

**Fields**

- <a id="UiDispatcher.schedule"></a>`schedule`: `Callable[[Callable[[float], object], float], object]` -- A function with signature (func, timeout) that schedules func on the GUI thread. Typically Clock.schedule_once.
- <a id="UiDispatcher.thread"></a>`thread`: `Thread | None` -- The thread `schedule` delivers on; None for a dispatcher that calls inline on the caller's thread.

<a id="UnfitArgument"></a>
## `lumascope.UnfitArgument`

A record ([`to_dict()`](#to_dict)).  
Held in: [`ServerRefusedError.errors`](#ServerRefusedError.errors).

One argument of a request that does not fit its member, as the request reader found it.

**Fields**

- <a id="UnfitArgument.loc"></a>`loc`: `tuple[str | int, ...]` -- Where the argument is: `'body'`, `'query'` or `'path'`, then its name and, inside it, the key or index.
- <a id="UnfitArgument.msg"></a>`msg`: `str` -- Why it does not fit, in the reader's words.
- <a id="UnfitArgument.type"></a>`type`: `str` -- The reader's code for why.

<a id="UsbBoundDriver"></a>
## `lumascope.UsbBoundDriver`

A record ([`to_dict()`](#to_dict)).  
Held in: [`UsbCensusDevice.driver`](#UsbCensusDevice.driver).

The driver Windows has bound to a USB device, and whether it started it.

**Fields**

- <a id="UsbBoundDriver.date"></a>`date`: `str | None` -- The bound package's date.
- <a id="UsbBoundDriver.inf"></a>`inf`: `str | None` -- The bound package's published INF (`oem12.inf`).
- <a id="UsbBoundDriver.interface_guids"></a>`interface_guids`: `tuple[str, ...] | None` -- The device interface GUIDs the bound package registered for the device; None when no package registered any.
- <a id="UsbBoundDriver.ours"></a>`ours`: `bool` -- Whether the bound package is LumaViewPro's.
- <a id="UsbBoundDriver.parent"></a>`parent`: `str | None` -- The instance ID of the hub the device is on; None when Windows names none.
- <a id="UsbBoundDriver.problem_code"></a>`problem_code`: `int | None` -- Device Manager's problem code; None or 0 for none. A driver bound with a problem code was not started by Windows (31: its driver could not be loaded).
- <a id="UsbBoundDriver.problem_status"></a>`problem_status`: `int | None` -- The Windows status behind the problem code, its 32 bits unsigned; None or 0 for none.
- <a id="UsbBoundDriver.provider"></a>`provider`: `str | None` -- The bound package's provider.
- <a id="UsbBoundDriver.service"></a>`service`: `str | None` -- The bound driver's service (`WinUSB`, `libusbK`, `libusb0`); None when no driver is bound, and the package fields with it.
- <a id="UsbBoundDriver.unreadable"></a>`unreadable`: `tuple[str, ...]` -- Each property Windows gave in a type LumaViewPro does not read, with that type; empty when every one was read.
- <a id="UsbBoundDriver.version"></a>`version`: `str | None` -- The bound package's version.

<a id="UsbBusCensus"></a>
## `lumascope.UsbBusCensus`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`DiagnosticsAPI.read_usb_census`](#DiagnosticsAPI.read_usb_census).

What is on the USB bus of each vendor a Lumascope is built from.

**Fields**

- <a id="UsbBusCensus.devices"></a>`devices`: `tuple[UsbCensusDevice, ...]` -- Each device of a Lumascope vendor (Cypress, Basler, IDS, Microchip, Raspberry Pi), present or seen before, then each other present device Windows has a problem code for, in the order the host listed them; empty when `unreadable`.
- <a id="UsbBusCensus.source"></a>`source`: `str` -- What the host read the bus through: `"Windows' device list"`, the USB library and its version, or `'the simulated bus'`.
- <a id="UsbBusCensus.unreadable"></a>`unreadable`: `str | None` -- Why the host's device list could not be read (Windows' device list failed, or off Windows the USB library is not in use); None when it was read. What is on the bus is then not known, never empty.

<a id="UsbCensusDevice"></a>
## `lumascope.UsbCensusDevice`

A record ([`to_dict()`](#to_dict)).  
Held in: [`UsbBusCensus.devices`](#UsbBusCensus.devices).

One device on the USB bus, each layer the host could read.

**Fields**

- <a id="UsbCensusDevice.driver"></a>`driver`: `UsbBoundDriver | None` -- The driver Windows bound to it, whose package, and whether Windows started it; None off Windows, or when a property it is decided by could not be read (named in `unreadable`).
- <a id="UsbCensusDevice.instance_id"></a>`instance_id`: `str | None` -- Windows' instance ID; None off Windows.
- <a id="UsbCensusDevice.location"></a>`location`: `str | None` -- Where it is: Windows' port and hub, or the USB library's bus and port path; None when neither is given.
- <a id="UsbCensusDevice.port_best_mbps"></a>`port_best_mbps`: `float | None` -- The fastest speed its port supports, in Mb/s; None when not read, as off Windows.
- <a id="UsbCensusDevice.present"></a>`present`: `bool` -- False for a device Windows saw before and does not see now.
- <a id="UsbCensusDevice.product_id"></a>`product_id`: `str | None` -- The USB product ID, as `vendor_id`.
- <a id="UsbCensusDevice.speed_mbps"></a>`speed_mbps`: `float | None` -- The speed it negotiated, in Mb/s; None when not read.
- <a id="UsbCensusDevice.unreadable"></a>`unreadable`: `tuple[str, ...]` -- Each layer the host could not read for it, with why.
- <a id="UsbCensusDevice.vendor"></a>`vendor`: `str | None` -- Which part of a Lumascope its vendor makes (`'Basler'`, `'Cypress (the Lumascope Classic)'`); None for a device of another vendor, listed for its problem code.
- <a id="UsbCensusDevice.vendor_id"></a>`vendor_id`: `str | None` -- The USB vendor ID, four hex digits upper case; None where Windows names none (a hub).

<a id="UsbDeviceBinding"></a>
## `lumascope.UsbDeviceBinding`

A record ([`to_dict()`](#to_dict)).  
Held in: [`UsbIdentityBindings.devices`](#UsbIdentityBindings.devices).

One device of a USB identity and the driver Windows has bound to it.

**Fields**

- <a id="UsbDeviceBinding.date"></a>`date`: `str | None` -- The bound package's date.
- <a id="UsbDeviceBinding.inf"></a>`inf`: `str | None` -- The bound package's published INF (`oem12.inf`).
- <a id="UsbDeviceBinding.instance_id"></a>`instance_id`: `str` -- Windows' instance ID: the identity, a backslash, then the device's serial or port.
- <a id="UsbDeviceBinding.interface_guids"></a>`interface_guids`: `tuple[str, ...] | None` -- The device interface GUIDs the bound package registered for the device; None when no package registered any.
- <a id="UsbDeviceBinding.location"></a>`location`: `str | None` -- The port and hub Windows names (`Port_#0002.Hub_#0001`); None when it names none.
- <a id="UsbDeviceBinding.ours"></a>`ours`: `bool` -- Whether the bound package is LumaViewPro's.
- <a id="UsbDeviceBinding.parent"></a>`parent`: `str | None` -- The instance ID of the hub the device is on; None when Windows names none.
- <a id="UsbDeviceBinding.present"></a>`present`: `bool` -- False for a device seen before on another port or at another time, which keeps its binding until it is matched afresh.
- <a id="UsbDeviceBinding.problem_code"></a>`problem_code`: `int | None` -- Device Manager's problem code; None or 0 for none. A driver bound with a problem code was not started by Windows (31: its driver could not be loaded).
- <a id="UsbDeviceBinding.problem_status"></a>`problem_status`: `int | None` -- The Windows status behind the problem code, its 32 bits unsigned; None or 0 for none.
- <a id="UsbDeviceBinding.provider"></a>`provider`: `str | None` -- The bound package's provider.
- <a id="UsbDeviceBinding.service"></a>`service`: `str | None` -- The bound driver's service (`WinUSB`, `libusbK`, `libusb0`); None when no driver is bound, and the package fields with it.
- <a id="UsbDeviceBinding.unreadable"></a>`unreadable`: `tuple[str, ...]` -- Each property Windows gave in a type LumaViewPro does not read, with that type; empty when every one was read.
- <a id="UsbDeviceBinding.version"></a>`version`: `str | None` -- The bound package's version.

<a id="UsbIdentityBindings"></a>
## `lumascope.UsbIdentityBindings`

A record ([`to_dict()`](#to_dict)).  
Returned by: [`ScopeSession.apply_remedy`](#ScopeSession.apply_remedy).

A USB identity of a Lumascope Classic and each of its devices' drivers.

**Fields**

- <a id="UsbIdentityBindings.devices"></a>`devices`: `tuple[UsbDeviceBinding, ...]` -- Every device of it, present or seen before.
- <a id="UsbIdentityBindings.hardware_id"></a>`hardware_id`: `str` -- `USB\VID_04B4&PID_8613` (the bootloader) or `USB\VID_04B4&PID_EA17` (the running firmware).
- <a id="UsbIdentityBindings.name"></a>`name`: `str` -- Its name in Device Manager.
- <a id="UsbIdentityBindings.usable"></a>`usable`: `bool` -- False when a present device is on no driver, on a package not LumaViewPro's, or on LumaViewPro's and not started by Windows (a problem code), which the camera's connect refuses whatever else could drive it; a device seen before does not count, since it is matched afresh when plugged.

<a id="Video"></a>
## `lumascope.Video`

A record ([`to_dict()`](#to_dict)).  
Taken by: [`PostProcessingAPI.build`](#PostProcessingAPI.build), [`PostProcessingAPI.start_build`](#PostProcessingAPI.start_build).

A video, as `build` takes it: each position's time series to one video.

**Fields**

- <a id="Video.frame_rate_fps"></a>`frame_rate_fps`: `float | str | None = None` -- The playback rate, a finite number of at least 1 or its text; None plays a recording as it was recorded: each frame at the time it was taken, so a lost frame is a gap, or evenly at its measured rate when its first frame states no time; a protocol's stills then play at 5 frames a second.
- <a id="Video.timestamp_overlay"></a>`timestamp_overlay`: `bool = False` -- Whether each frame shows its time.

<a id="VideoConfig"></a>
## `lumascope.VideoConfig`

A record ([`to_dict()`](#to_dict)).  
Held in: [`StepRecord.video_config`](#StepRecord.video_config).

What a video step records.

A step carries no rate: every recording keeps every frame the camera
delivers, or samples down to the one global limit (`video.max_fps`).

**Fields**

- <a id="VideoConfig.duration_s"></a>`duration_s`: `float | None` -- How long the step records, in seconds. None where the step's config does not say; a step that records no video may not say.

<a id="VideoProgress"></a>
## `lumascope.VideoProgress`

A record ([`to_dict()`](#to_dict)).  
Delivered by: [`RunEvents.video_progress`](#RunEvents.video_progress).

Where a video step is, as its `video_progress` event says.

A step that ends before it records sends no phase and no `ENDED`.

**Fields**

- <a id="VideoProgress.elapsed_s"></a>`elapsed_s`: `float | None = None` -- Seconds recorded so far, never past `total_s`; None outside `RECORDING`.
- <a id="VideoProgress.phase"></a>`phase`: `VideoPhase` -- `RECORDING`, `WRITING` or `ENDED`. `ENDED` is sent once, after the last `RECORDING` or `WRITING` event, however the step ends.
- <a id="VideoProgress.progress_pct"></a>`progress_pct`: `float | None = None` -- The percentage of the recorded frames written so far; None outside `WRITING`.
- <a id="VideoProgress.total_s"></a>`total_s`: `float | None = None` -- The step's recording duration in seconds; None outside `RECORDING`.

<a id="WorkItem"></a>
## `lumascope.WorkItem`

A record ([`to_dict()`](#to_dict)).  
Held in: [`LiveWork.work`](#LiveWork.work).

One piece of work the session is still doing.

**Fields**

- <a id="WorkItem.discardable"></a>`discardable`: `bool = False` -- True when `ScopeSession.discard_pending_video` drops what this work has left; a host offers that discard only while some item says so.
- <a id="WorkItem.elapsed_s"></a>`elapsed_s`: `float | None = None` -- Seconds a recording has recorded so far, a manual one's or a run's video step's; None for all other work.
- <a id="WorkItem.kind"></a>`kind`: `WorkKind` -- Where the work runs.
- <a id="WorkItem.left"></a>`left`: `int | None = None` -- How many frames, images or builds it still has to finish, when it counts them; None when it does not.
- <a id="WorkItem.name"></a>`name`: `str` -- What it is, in words a person reads.
- <a id="WorkItem.progress_pct"></a>`progress_pct`: `float | None = None` -- How far a build has got, as its own progress last said; None before it has said, or for work that reports none.
- <a id="WorkItem.stuck_write"></a>`stuck_write`: `str | None = None` -- The write in flight, named for a person, once it is stuck rather than slow: from the moment a new run would be refused `'files_writing_stalled'` for it, never before. Only a run's images (`RUN_FILES`) are ever stuck; None while their writes make progress, and for all other work.
- <a id="WorkItem.total_s"></a>`total_s`: `float | None = None` -- How long that recording records, when it has a length (a run's video step); None otherwise.

<a id="ZProject"></a>
## `lumascope.ZProject`

A record ([`to_dict()`](#to_dict)).  
Taken by: [`PostProcessingAPI.build`](#PostProcessingAPI.build), [`PostProcessingAPI.start_build`](#PostProcessingAPI.start_build).

A z-projection, as `build` takes it: each Z-stack to one image.

**Fields**

- <a id="ZProject.method"></a>`method`: `ZProjectMethod = ZProjectMethod.MAX` -- How each stack's slices are reduced.

<a id="build_app"></a>
## `lumascope.build_app`

```python
def build_app(session: ScopeSession, *, bound: bool = False) -> fastapi.FastAPI
```

Marks: in-process.

The application serving `session`'s wire members under `/api/v1/`.

The OpenAPI description is at `/api/v1/openapi.json` and the
interactive reference at `/docs`. The event stream hears the scope
while the application is served, from its startup to its shutdown.
Its close is `app.state.closing`; its live view `app.state.live`.

When `session`'s `rest_api` lists `allowed_clients`, a request from
a client at any other address is refused `client_not_allowed` on every
route, whoever serves the application; it is read from the peer alone,
never from a header naming another.

**Args**

- `session`: The session the application serves, as `ScopeSession.create` brings it up; every route calls into it.
- `bound`: The application is served on `rest_api`'s own address and port, as `build_server` serves it. A request whose `Host` names another is then refused `wrong_host`, and one a page from another site sent `foreign_origin`, before any route sees it, so no web page the user opens can drive the scope. A host that mounts the application in its own server, or a test client, leaves it False: it is not served at that address.

**Raises**

- `ConfigurationDefectError`: `'route_shadowed'`, a Session member is named as one of the server's own routes, so a client could not reach it.
- `RestServerNotStartedError`: A `rest_api` setting cannot be used, so the application would not know whom to admit.

**Outcomes**

- [`ConfigurationDefectError`](#ConfigurationDefectError): `route_shadowed`
- [`RestServerNotStartedError`](#RestServerNotStartedError): `rest_server_not_started`

<a id="build_server"></a>
## `lumascope.build_server`

```python
def build_server(session: ScopeSession, *, shut_down: Callable[[], None]) -> Server
```

Marks: in-process.

The server for `session`'s API, bound and configured; its `run()` serves it.

Every host serves through it: the window, `python -m lumascope.rest`,
and a program serving a session it brought up itself. Where it serves
and whom it admits are `session`'s `rest_api` settings, judged
first: one address of this computer, and when `allowed_clients`
lists any, only a client at an address in it. The port is bound and
the configuration loaded by this call, so a failure is raised here and
nothing serves.

**Args**

- `session`: The session served, whose `rest_api` settings say where and to whom.
- `shut_down`: The host's close of `session`, run inside the server's close; the server never closes the session any other way. When `run()` returns with `close_begun` false, the server stopped before it served and the host shuts `session` down itself.

**Returns**

Server: The server, not yet serving: its `run()` serves it, its `close()` closes it and, through `shut_down`, the session, and its `reach` is how a client reaches it.

**Raises**

- `RestServerNotStartedError`: A `rest_api` setting cannot be used, or the address and port could not be taken: another program on the port, or an address that is not this computer's (a network cable not yet plugged in withdraws its address).

**Outcomes**

- [`RestServerNotStartedError`](#RestServerNotStartedError): `rest_server_not_started`

<a id="configure_logging"></a>
## `lumascope.configure_logging`

```python
def configure_logging(*, log_files: bool = True) -> None
```

Marks: in-process.

Configure LumaViewPro's logging in this process: its log files, or none.

A script logs by default: its first `ScopeSession.load_user_settings`
or `ScopeSession.create` starts the log folder, so it leaves the support
bundle. Call this before that only to catch what comes earlier, or with
`log_files=False` to open no file at all. The files hang off
`LVP`, the one logger LumaViewPro logs everything under: the root
logger, `logging.basicConfig()` and the script's own records stay the
script's, and LumaViewPro's records also reach the script's logging as
any library's do.

**Args**

- `log_files`: False to open no log file in this process; the session then starts none either.

**Raises**

- `LoggingConfigurationRefusedError`: `'logging_configured_otherwise'`, the process's logging is already configured another way: a decline after the files opened, the files after a decline, or either in a LumaViewPro program, which owns its process's logging. Nothing was changed. Asking for what the process has is a no-op.

**Outcomes**

- [`LoggingConfigurationRefusedError`](#LoggingConfigurationRefusedError): `logging_configured_otherwise`

<a id="outcome_of"></a>
## `lumascope.outcome_of`

```python
def outcome_of(exception: BaseException) -> Outcome
```

Marks: in-process.  
Raises nothing.

The `Outcome` the API reports for `exception`: its kind, title, words and remedy.

**Args**

- `exception`: The exception to read, raised or not: any exception, a cancellation and one the API does not declare included.

## Closed sets

A closed set crosses the wire as its value, and in Python equals its value's string. Each value is listed as it is sent; its Python member is the value upper-cased, or named in parentheses where it is spelled otherwise.

<a id="AcquireMode"></a>
### `lumascope.AcquireMode`

Held in: [`ChannelSettings.acquire`](#ChannelSettings.acquire), [`StepRecord.acquire`](#StepRecord.acquire).  
Taken by: [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings).

What a channel captures: an image or a video.

A channel that captures nothing holds None, not a member. The values are
the ones the settings and a protocol file store, so neither changes.

- `image`
- `video`

<a id="AutoGainConvergence"></a>
### `lumascope.AutoGainConvergence`

Held in: [`AutoGainLock.state`](#AutoGainLock.state), [`FrameRecord.auto_gain`](#FrameRecord.auto_gain).

Where a continuous auto-gain arm landed when the capture locked it.

The camera's loop moves two axes, exposure and gain, so a limit state
is the pair at one end of both; an exposure at its ceiling with gain
still under its limit is a converged lock, the loop having raised gain
instead.

CONVERGED: target brightness reached inside the arm's range.
AT_MAXIMUM: exposure at the arm's ceiling and gain at its maximum -- the
    scene is too dark for the range, so target brightness was not
    reached.
AT_MINIMUM: exposure at or below the class usable floor and gain at its
    minimum -- the scene is too bright for the range.
FAILED: the camera reported no usable achieved value, so the capture
    ran without an exposure/gain evidence gate.
The limit states are outcomes, not failures: the frame is saved with
the achieved values and a run continues.

- `CONVERGED`
- `AT_MAXIMUM`
- `AT_MINIMUM`
- `FAILED`

<a id="AutoGainProfile"></a>
### `lumascope.AutoGainProfile`

Held in: [`AutoGainSettings.profile`](#AutoGainSettings.profile).

Which axis a camera's auto loop moves first toward its target.

**Attributes**

- `MINIMIZE_GAIN`: Exposure first; gain rises from its lower bound only once exposure is at its upper bound. Read noise stays lowest, at the cost of exposure time: transmitted light, which is bright.
- `MINIMIZE_EXPOSURE`: Gain first; exposure grows from its lower bound only once gain is at its upper bound. The light is on for the shortest time: emitted light, which bleaches.

- `minimize_gain`
- `minimize_exposure`

<a id="Axis"></a>
### `lumascope.Axis`

Returned by: [`MotionAPI.axes_without_position`](#MotionAPI.axes_without_position).  
Held in: [`AxisStateUnknownError.axes_without_position`](#AxisStateUnknownError.axes_without_position), [`PositionOutOfRangeError.axis`](#PositionOutOfRangeError.axis), [`ProtocolRunRefusedError.axes_without_position`](#ProtocolRunRefusedError.axes_without_position), [`RunOutcome.axes_without_position`](#RunOutcome.axes_without_position), [`ScopeCapabilities.axes`](#ScopeCapabilities.axes).  
Taken by: [`MotionAPI.axis_limits`](#MotionAPI.axis_limits), [`SimulationAPI.fail_home`](#SimulationAPI.fail_home), [`SimulationAPI.hold_axis`](#SimulationAPI.hold_axis).

An axis a motion member names: a stage axis, or the turret, T.

The turret has a slot, not a position (`TurretStatus`), so a member
that answers a position takes a `StageAxis`.

- `X`
- `Y`
- `Z`
- `T`

<a id="AxisState"></a>
### `lumascope.AxisState`

Returned by: [`MotionAPI.axes_without_position`](#MotionAPI.axes_without_position).  
Held in: [`AxisPosition.state`](#AxisPosition.state), [`AxisStateUnknownError.axes_without_position`](#AxisStateUnknownError.axes_without_position), [`ProtocolRunRefusedError.axes_without_position`](#ProtocolRunRefusedError.axes_without_position), [`RunOutcome.axes_without_position`](#RunOutcome.axes_without_position), [`TurretStatus.state`](#TurretStatus.state).

Possible states for a motion axis.

- `unknown`
- `idle`
- `moving`
- `homing`

<a id="Background"></a>
### `lumascope.Background`

Held in: [`ChannelRecord.background`](#ChannelRecord.background).

What a channel's field of view looks like, which is not its modality's:
darkfield is transmitted light on a dark field.

- `bright`
- `dark`

<a id="Board"></a>
### `lumascope.Board`

Returned by: [`Lumascope.unconnected_parts`](#Lumascope.unconnected_parts).  
Held in: [`DisconnectFailure.board`](#DisconnectFailure.board), [`PartStatus.part`](#PartStatus.part), [`ProtocolRunRefusedError.unconnected_parts`](#ProtocolRunRefusedError.unconnected_parts), [`RunOutcome.unconnected_parts`](#RunOutcome.unconnected_parts).  
Taken by: [`SimulationAPI.delay_reply`](#SimulationAPI.delay_reply), [`SimulationAPI.drop_replies`](#SimulationAPI.drop_replies), [`SimulationAPI.reboot`](#SimulationAPI.reboot), [`SimulationAPI.replug`](#SimulationAPI.replug), [`SimulationAPI.silence`](#SimulationAPI.silence), [`SimulationAPI.unplug`](#SimulationAPI.unplug), [`SimulationAPI.unsilence`](#SimulationAPI.unsilence).

A board a scope is brought up from, in the order bring-up connects them.

The parts that connect, and so the ones that can be not connected: the
bring-up record's parts, `Lumascope.unconnected_parts`, and the
boards a simulated fault targets. Each is also a `Part`, by the same
value, so `Part(board)` is the board's part.

- `motor`
- `led`
- `camera`

<a id="Caller"></a>
### `lumascope.Caller`

Held in: [`ControlSession.taken_by`](#ControlSession.taken_by), [`ControlSessionRefusedError.holder_trigger`](#ControlSessionRefusedError.holder_trigger), [`DiagnosticRefusedError.holder_trigger`](#DiagnosticRefusedError.holder_trigger), [`HardwareCommandRefusedError.holder_trigger`](#HardwareCommandRefusedError.holder_trigger), [`PostProcessingRefusedError.holder_trigger`](#PostProcessingRefusedError.holder_trigger), [`ProtocolRunRefusedError.holder_trigger`](#ProtocolRunRefusedError.holder_trigger), [`RecordingRefusedError.holder_trigger`](#RecordingRefusedError.holder_trigger).

Which host a call came through.

- `gui`
- `rest`
- `api`

<a id="CameraAutoMode"></a>
### `lumascope.CameraAutoMode`

Returned by: [`CameraAPI.auto_exposure`](#CameraAPI.auto_exposure), [`CameraAPI.auto_gain`](#CameraAPI.auto_gain).  
Taken by: [`CameraAPI.apply`](#CameraAPI.apply), [`CameraAPI.set_auto_exposure`](#CameraAPI.set_auto_exposure), [`CameraAPI.set_auto_gain`](#CameraAPI.set_auto_gain).

What one of the camera's auto loops is doing, as the camera reports it.

ONCE: a one-shot the camera is still running; it turns itself Off when
    done, so it is the one mode that changes without a write.

- `Off`
- `Once`
- `Continuous`

<a id="CameraReadAnswer"></a>
### `lumascope.CameraReadAnswer`

Held in: [`SimulatedCameraReadRefusal.answer`](#SimulatedCameraReadRefusal.answer).  
Taken by: [`SimulationAPI.refuse_camera_read`](#SimulationAPI.refuse_camera_read).

How a failed camera read fails.

- `failed`
- `removed`

<a id="CameraReadNode"></a>
### `lumascope.CameraReadNode`

Held in: [`SimulatedCameraReadRefusal.node`](#SimulatedCameraReadRefusal.node).  
Taken by: [`SimulationAPI.refuse_camera_read`](#SimulationAPI.refuse_camera_read).

A camera setting whose read a simulated fault can fail.

- `gain`
- `exposure`
- `frame_size`
- `frame_grid`
- `binning`
- `pixel_format`
- `pixel_formats`
- `black_level`
- `black_level_range`
- `frame_rate`
- `minimum_exposure`
- `auto_gain`
- `auto_exposure`
- `grabbing`

<a id="CameraShutter"></a>
### `lumascope.CameraShutter`

Held in: [`ScopeCapabilities.camera_shutter`](#ScopeCapabilities.camera_shutter).

How a camera's sensor exposes a frame, as its datasheet entry says.

- `rolling`
- `global`

<a id="CameraWriteAnswer"></a>
### `lumascope.CameraWriteAnswer`

Held in: [`SimulatedCameraWriteRefusal.answer`](#SimulatedCameraWriteRefusal.answer).  
Taken by: [`SimulationAPI.refuse_camera_write`](#SimulationAPI.refuse_camera_write).

What a refused camera write answers.

- `raise`
- `removed`
- `no_answer`
- `unreported`

<a id="CameraWriteNode"></a>
### `lumascope.CameraWriteNode`

Held in: [`SimulatedCameraWriteRefusal.node`](#SimulatedCameraWriteRefusal.node).  
Taken by: [`SimulationAPI.refuse_camera_write`](#SimulationAPI.refuse_camera_write).

A camera setting whose write a simulated fault can refuse.

- `gain`
- `exposure`
- `auto_exposure`
- `frame_size`
- `binning`
- `pixel_format`
- `black_level`
- `auto_gain`
- `auto_gain_once`

<a id="Counter"></a>
### `lumascope.Counter`

Held in: [`Credit.by`](#Credit.by).

Who counted a frame toward a change: the capture's drain, a grab
(a capture's own, or the engineering grab, which waits for no change),
or its delivery, which counts every frame the camera hands over,
whatever host reads it.

A capture's wait can be met by frames another consumer counted, so the
record of a wait names who counted each frame.

- `drain`
- `grab`
- `delivery`

<a id="DisconnectStep"></a>
### `lumascope.DisconnectStep`

Held in: [`DisconnectFailure.step`](#DisconnectFailure.step).

What the scope's shutdown does to a board: the LEDs' off, the motor STOP, the board's own disconnect.

- `leds_off`
- `motor_stop`
- `disconnect`

<a id="EntryKind"></a>
### `lumascope.EntryKind`

Held in: [`LiveFolderEntry.kind`](#LiveFolderEntry.kind).

What a live-folder listing's entry is.

- `file`
- `folder`

<a id="FilesOutcome"></a>
### `lumascope.FilesOutcome`

Held in: [`FilesWritten.outcome`](#FilesWritten.outcome), [`RunEvents.files_written`](#RunEvents.files_written), [`RunFiles.outcome`](#RunFiles.outcome).

What became of a run's images once its writes are done.

`WRITTEN` when every image the run captured is on disk;
`INCOMPLETE` when some are not -- a write that failed, or writes
given up on by a writer recovery or a shutdown.

- `written`
- `incomplete`

<a id="FrameChunk"></a>
### `lumascope.FrameChunk`

Taken by: [`SimulationAPI.withhold_chunk`](#SimulationAPI.withhold_chunk).

A chunk the simulated camera's frames carry, which a fault can withhold.

- `FrameID`
- `Timestamp`
- `ExposureTime`
- `Gain`

<a id="FrameValiditySource"></a>
### `lumascope.FrameValiditySource`

Returned by: [`ImagingAPI.recorded_changes`](#ImagingAPI.recorded_changes).  
Held in: [`CaptureFailedError.source`](#CaptureFailedError.source), [`Change.source`](#Change.source), [`ScopeCapabilities.frame_rules`](#ScopeCapabilities.frame_rules).  
Taken by: [`ImagingAPI.changes_in_force`](#ImagingAPI.changes_in_force), [`ScopeSession.capture_still`](#ScopeSession.capture_still).

What changed, for a capture to wait out.

- `led`
- `gain`
- `exposure`
- `xy_move`
- `z_move`
- `turret`
- `auto_gain`
- `pixel_format`
- `frame_size`
- `binning`
- `black_level`
- `high_conversion_gain`
- `line_noise_reduction`
- `caller`

<a id="GpuHybridType"></a>
### `lumascope.GpuHybridType`

Held in: [`GpuAdapter.hybrid`](#GpuAdapter.hybrid).

How Windows types a GPU on a PC with an integrated GPU beside a discrete one.

On such a PC (a hybrid PC) Windows types the GPU it boots on, the one
driving the built-in panel, integrated, and the one beside it with no
display outputs discrete: the GPU its Graphics setting names High
performance. A PC of one GPU, or of cards that each drive a monitor,
has neither.

- `integrated`
- `discrete`
- `neither`
- `both`
- `unread`

<a id="Holder"></a>
### `lumascope.Holder`

Held in: [`ControlSessionRefusedError.holder`](#ControlSessionRefusedError.holder), [`DiagnosticRefusedError.holder`](#DiagnosticRefusedError.holder), [`HardwareCommandRefusedError.holder`](#HardwareCommandRefusedError.holder), [`PostProcessingRefusedError.holder`](#PostProcessingRefusedError.holder), [`ProtocolRunRefusedError.holder`](#ProtocolRunRefusedError.holder), [`RecordingRefusedError.holder`](#RecordingRefusedError.holder).

What holds the microscope when a refusal names its holder.

- `diagnostic`
- `home`
- `protocol`
- `recording`
- `autofocus`

<a id="HomeFault"></a>
### `lumascope.HomeFault`

Taken by: [`SimulationAPI.fail_home`](#SimulationAPI.fail_home).

How a home fails, as the EL-0940 firmware's simulated hardware takes it.

- `switch_never_trips`
- `stall`
- `absent`

<a id="HomeTarget"></a>
### `lumascope.HomeTarget`

Taken by: [`MotionAPI.home`](#MotionAPI.home), [`MotionAPI.start_home`](#MotionAPI.start_home).  
Handed to a callback of: [`ScopeSession.run_application_session`](#ScopeSession.run_application_session), [`ScopeSession.start_application_session`](#ScopeSession.start_application_session).

What a home takes: Z, the turret, or every axis the board has.

X and Y home only with the rest.

- `Z`
- `T`
- `ALL`

<a id="IdentitySource"></a>
### `lumascope.IdentitySource`

Held in: [`ChannelIdentity.source`](#ChannelIdentity.source).

Which rung of the identity resolver answered.

- `motorconfig`
- `scopes`
- `stock`
- `unresolved`

<a id="ImageMode"></a>
### `lumascope.ImageMode`

Returned by: [`CameraAPI.image_mode`](#CameraAPI.image_mode).  
Taken by: [`CameraAPI.set_image_mode`](#CameraAPI.set_image_mode).

The image mode captures are taken and saved in.

Every mode is offered on every camera. A full-depth mode keeps the
pixels at the depth the frame has: 12 bits where the camera delivers 12,
8 on an 8-bit camera, and a sum at the bits it can reach.

- `8bit` (`EIGHT_BIT`) -- an 8-bit capture, saved as 8-bit mono.
- `12bit_scientific` (`SCIENTIFIC`) -- full depth, saved right-aligned, the file stating its significant bits.
- `12bit_scaled` (`SCALED`) -- full depth, saved shifted to fill the 16-bit container, the file stating its significant bits.
- `12bit_false_color_rgb` (`FALSE_COLOR_RGB`) -- full depth, saved shifted to fill the 16-bit container as the scaled mode is, and a channel shown in false color as 3-channel RGB in its color.

<a id="Interlock"></a>
### `lumascope.Interlock`

Returned by: [`MotionAPI.read_interlocks`](#MotionAPI.read_interlocks).

A stage hardware interlock. Either one, open, refuses a home; the
lid also refuses a move and stops one under way.

Its value is also the reason the driver's fault carries when the
interlock stops a command, which stays a string, as every reason does;
a command it stopped before anything moved is refused
(`HardwareCommandRefusedError`) with a reason of its own,
`'lid_open_before_motion'` or `'stage_unpowered_before_motion'`.

- `lid_open`
- `stage_unpowered`

<a id="LedCommandSet"></a>
### `lumascope.LedCommandSet`

Held in: [`LedBoardInfo.command_set`](#LedBoardInfo.command_set).

The LED board's text command set, as `led_info.command_set` names it.

INFO predates the v2 firmware; SELFTEST, I2CSCAN and the LEDREAD
current reads came with it. A board with no text command channel at
all (the FX2's LED peripheral) answers None.

- `legacy`
- `v2`

<a id="LedState"></a>
### `lumascope.LedState`

Held in: [`LedReading.state`](#LedReading.state).  
Handed to a callback of: [`IlluminationAPI.add_led_listener`](#IlluminationAPI.add_led_listener), [`IlluminationAPI.remove_led_listener`](#IlluminationAPI.remove_led_listener).

What an LED address is doing, as far as the API can vouch for it.

- `lit`
- `dark`
- `unknown`

<a id="LeftOutReason"></a>
### `lumascope.LeftOutReason`

Held in: [`LeftOutImage.reason`](#LeftOutImage.reason).

Why a cell count left out an image in the folder it counted.

`NOT_IN_RECORD`: the folder is a run's, and its record names no
capture or build that wrote the image. `QUICK_ENHANCE_COPY`: the
image is a Quick Enhance copy, told by its recipe beside it, in a folder
with no run record. `OTHER_CHANNEL`: the count was of one channel, and
the image was taken in another, or states none.

- `not_in_record`
- `quick_enhance_copy`
- `other_channel`

<a id="LightTiming"></a>
### `lumascope.LightTiming`

Held in: [`FrameRecord.illumination_timing`](#FrameRecord.illumination_timing).

When a record's LED currents were read.

BEFORE_GRAB: before the grab that took the frame (a still): the LEDs
    lit for it.
ON_ARRIVAL: as the frame arrived from the camera (a recorded frame):
    the LEDs lit then, which is after the frame's exposure.

- `before_grab`
- `on_arrival`

<a id="MergeReason"></a>
### `lumascope.MergeReason`

Held in: [`RunOutcome.merge_reason`](#RunOutcome.merge_reason).

Why a run's merge produced no file: `CompositeFailedError`'s reasons, each meaning its own.

For `MERGE_ERROR` the reason of what the merge failed with, when that
had one, is the outcome's `merge_failure`.

- `no_run_dir`
- `no_composite_config`
- `merge_failed`
- `merge_error`
- `merge_not_started`
- `cleanup_error`

<a id="Modality"></a>
### `lumascope.Modality`

Held in: [`ChannelRecord.modality`](#ChannelRecord.modality).

The kind of light a channel images.

- `transmitted`
- `fluorescence`
- `luminescence`

<a id="MotorCommandSet"></a>
### `lumascope.MotorCommandSet`

Held in: [`MotorBoardInfo.command_set`](#MotorBoardInfo.command_set).

The motor board's text command set, as `motor_info.command_set` names it.

The EL-0940's (INFO, FULLINFO, ACTUAL_R, SPI and the rest). A board
with no text command channel (the TMCM-6110, which speaks binary
datagrams), or no board connected, answers None.

- `text`

<a id="OutcomeKind"></a>
### `lumascope.OutcomeKind`

Held in: [`Notification.kind`](#Notification.kind), [`Outcome.kind`](#Outcome.kind).

What an outcome is, read from its type by the reporter.

A string enum, so the value crosses a wire as itself. `UNCLASSIFIED`
is a post made straight to the center rather than through the
reporter: its kind was never declared, so the record says so rather
than guessing from its severity. `QUIET` is never delivered to a
listener, since a quiet outcome is never shown; it is the kind a caller
that receives one as its answer reads.

- `refusal`
- `fault`
- `notice`
- `quiet`
- `unclassified`

<a id="OutputFormat"></a>
### `lumascope.OutputFormat`

Held in: [`SavedStill.output_format`](#SavedStill.output_format).

The formats a capture is saved in.

The values are spelled as the settings files hold them verbatim -- none
can be renamed without a settings migration; the selectors show their
own labels. `HYPERSTACK` swaps per-step TIFF writes for a post-run
per-well stack build.

- `TIFF`
- `OME-TIFF` (`OME_TIFF`)
- `JPG`
- `OME-TIFF Hyperstack` (`HYPERSTACK`)

<a id="Part"></a>
### `lumascope.Part`

Held in: [`MissingPart.part`](#MissingPart.part).

A part of a scope that a command can need and the scope can lack.

A board, by its board's value; a motion part: the motors, a stage
axis's motor (`AXIS`, its axis beside it), the turret, the XY stage;
a channel and a channel's LED (their channel beside them); an LED board
address (its address beside it); and the features a board may not
have: fan control, the motor drivers' status, LED engineering mode, the
LED selftest, text commands. A refusal names the one it lacked as a
`MissingPart`.

- `motor`
- `led`
- `camera`
- `motors`
- `axis`
- `turret`
- `xy_stage`
- `channel`
- `channel_led`
- `led_address`
- `fan_control`
- `motor_driver_status`
- `led_engineering_mode`
- `led_selftest`
- `text_commands`

<a id="PartReason"></a>
### `lumascope.PartReason`

Held in: [`PartStatus.reason`](#PartStatus.reason).

Why a part is not up, or the problem a part that is up met coming up.

Each carries its meaning, the phrase a list of parts names it by:
"Motor Controller (port in use)".

- `not_detected` -- not detected on USB.
- `port_in_use` -- port in use.
- `not_responding` -- not responding.
- `connect_failed` -- connect failed.
- `no_driver` -- no driver.
- `camera_driver_unavailable` -- not detected; a driver did not load.
- `led_driver_unavailable` -- not detected; a driver did not load.
- `fx2_failed` -- failed with the camera, the one USB device it is part of.
- `camera_firmware_missing` -- firmware file missing.
- `camera_driver_unusable` -- on no driver, one not LumaViewPro's, or ours not started.
- `camera_not_initialized` -- not opened.
- `camera_setup_failed` -- opened, set-up failed.
- `camera_bring_up_failed` -- LumaViewPro failed bringing it up.
- `safety_off_failed` -- safety LEDs-off not confirmed.
- `stream_not_started` -- stream did not start.
- `settings_not_applied` -- settings not applied.
- `camera_left` -- left during bring-up.
- `acceleration_not_set` -- acceleration limit not set.

<a id="PostProcessingOperation"></a>
### `lumascope.PostProcessingOperation`

Held in: [`BuildStep.operation`](#BuildStep.operation), [`ExcludedInput.kind`](#ExcludedInput.kind), [`SkippedBuild.operation`](#SkippedBuild.operation).

Every post-processing operation, by the name a person reads.

A post-processing outcome's words lead with its operation, so the
operations are a closed set: an operation outside it fails where its
outcome is built.

- `Composite`
- `Stitch`
- `Z-Projection` (`Z_PROJECTION`)
- `Video`
- `Hyperstack`
- `Cell Count` (`CELL_COUNT`)
- `Graphing`
- `Trendline`
- `Quick Enhance` (`QUICK_ENHANCE`)
- `Post-Processing` (`POST_PROCESSING`)

<a id="RecordingEndReason"></a>
### `lumascope.RecordingEndReason`

Held in: [`RecordingFinished.end_reason`](#RecordingFinished.end_reason).

Why a recording's frame selection ended, as its manifest states it.

`STOPPED` -- a person stopped it. `DURATION_ELAPSED` -- it ran
its length. `FRAME_BUDGET_FILLED` -- it kept the frames it was asked
for. `RUN_STOP` -- the run recording it was stopped.
`CAMERA_DISCONNECTED`, `CAMERA_STALLED` -- the camera left, or
stopped delivering frames. `DISK_SPACE_CRITICAL` -- the save drive
reached its floor. `WRITE_FAILED` -- the save location refused two
frames in a row, and its backlog was dropped; no manifest is written
for one, since the place it would go just refused the frames.
`START_FAILED` -- its caller did not finish
starting it; no manifest is written for one, since nothing was
recorded. `DISCARDED` -- its frames were given up before they were
written. `LANE_EXITED` -- a writer lane ended abnormally.
`ABORTED` -- a writer failed, and its backlog was dropped.

- `stopped`
- `duration_elapsed`
- `frame_budget_filled`
- `run_stop`
- `camera_disconnected`
- `camera_stalled`
- `disk_space_critical`
- `write_failed`
- `start_failed`
- `discarded`
- `lane_exited`
- `aborted`

<a id="RefusalCause"></a>
### `lumascope.RefusalCause`

Held in: [`Notification.cause`](#Notification.cause), [`Outcome.cause`](#Outcome.cause).

Whether a refused request could succeed later, and what must change for it to.

Declared on the refusal's type, per reason where one type mixes them, so
a server answers from the declaration (REST: 409 for `STATE`, 422 for
`REQUEST`, 503 for `RESTART`) and never from the exception's base: a
`ValueError` can be refused for the scope's state, as a live folder on
an unplugged drive is. A string enum, so the value crosses a wire as
itself: a REST problem carries it as `cause`.

**Attributes**

- `STATE`: The scope's state refused it -- a run is live, an axis is not homed, a drive is unplugged -- and the same request may succeed later.
- `REQUEST`: As sent, the request cannot succeed on this scope: a bad argument, a value outside a fixed rule or this hardware's range, hardware this scope does not have, a handle or a control session that no longer names anything live, a file already at the name. The caller changes the request.
- `RESTART`: Nothing the caller changes makes it succeed while this process runs -- the scope is disconnected, the motion monitor has ended, the session or the server is closing. Do not retry: the application must be restarted.

- `state`
- `request`
- `restart`

<a id="RemedyName"></a>
### `lumascope.RemedyName`

Held in: [`Remedy.member`](#Remedy.member).  
Taken by: [`ScopeSession.apply_remedy`](#ScopeSession.apply_remedy).

The remedies an outcome can name, each one the Session applies (`ScopeSession.apply_remedy`).

- `recover_file_writer`
- `repair_camera_driver`

<a id="RunEndReason"></a>
### `lumascope.RunEndReason`

Held in: [`RunOutcome.reason`](#RunOutcome.reason).

Why a run ended: every reason a run can end with.

The one place an ending is named, titled and classed, so the popup, the
run's outcome and the failure raised to a caller title one ending one
way wherever it was recorded, and the run's faults carry the failures
and nothing else.

- `completed` -- the run reached its end with every capture it was asked for.
- `stopped` -- the run's own stop ended it: its `Operation.stop()`, whoever called it.
- `stage_stopped` -- the stage was told to stop while the run was live, or a stop cut a move the run made (`RunEndedByStopNotice`).
- `shutdown` -- the session closed while the run was live.
- `captures_failed` -- the run reached its end without every capture it was asked for.
- `start_failed` -- the run's setup raised a fault of no other reason after the run was committed.
- `dispatch_refused` -- the run loop was refused when it was dispatched, so it never ran.
- `capture_location_failed` -- the run's folder could not be made at the capture location.
- `run_dir_init_failed` -- the run's folder was made and could not be initialized.
- `camera_lane_stalled` -- a camera command did not finish, so the run could not take the camera.
- `camera_read_failed` -- the camera's settings could not be read when the run took its snapshot of them.
- `run_loop_crashed` -- the run loop raised, or stopped without saying how the run ended.
- `hardware_disconnected` -- a part the run needs other than the camera, or several, was found disconnected.
- `camera_disconnected` -- the camera was found disconnected, as a recording's is.
- `consecutive_scan_failures` -- the scan failed too many times in a row with the hardware still present.
- `interlock` -- the stage's interlock refused a move during a scan.
- `position_lost` -- an axis lost its position during a scan, and nothing in a run homes it again.
- `disk_space_critical` -- free disk at the save location fell below what the run needs, so the run stopped to save what it has.
- `write_failed` -- the save location refused two frames in a row of a video step, so the run stopped, since its later steps write there too.
- `file_writer_stalled` -- saving stopped making progress, so the run stopped before it lost more captures.
- `video_writer_died` -- the writer of a video step failed.
- `camera_failure` -- the camera failed too many steps in a row.
- `autofocus_failed` -- a single-autofocus run's autofocus did not find focus.
- `autofocus_not_started` -- a single-autofocus run's autofocus was refused before the stage moved, its first window reaching past Z's travel.

<a id="RunStatus"></a>
### `lumascope.RunStatus`

Held in: [`RunOutcome.status`](#RunOutcome.status).

How a run ended, in five words.

`INCOMPLETE` is a run that reached its end without every capture it
was asked for; `ABORTED` is an ending someone asked for (a Stop, or
the application tearing the run down); `FAILED` is one the
instrument imposed, including the strike ceiling for scans that kept
failing; `FAILED_AT_START` is a run that could not begin after it
committed.

- `completed`
- `incomplete`
- `aborted`
- `failed`
- `failed_at_start`

<a id="SessionLifecycle"></a>
### `lumascope.SessionLifecycle`

Held in: [`LiveWork.lifecycle`](#LiveWork.lifecycle).

Where a session stands in its close.

`OPEN` until the close begins, and again after a close that raised
part-way, which can be called again; `CLOSING` while it runs, when
nothing new takes the scope; `CLOSED` once it finished, for good.

- `open`
- `closing`
- `closed`

<a id="SettingSource"></a>
### `lumascope.SettingSource`

Held in: [`FrameRecord.exposure_source`](#FrameRecord.exposure_source), [`FrameRecord.gain_source`](#FrameRecord.gain_source).

Where a record's exposure or gain came from.

FRAME: the frame's own chunk value, stamped by the camera on the frame
    (Pylon ace 2 / dart, the simulated camera).
READ: a read of the camera's setting beside the grab, for a frame that
    carries no chunk value (IDS, FX2, a Basler frame whose chunk was not
    delivered): the setting in force, not a measurement of the frame.

- `frame`
- `read`

<a id="SimulatorTier"></a>
### `lumascope.SimulatorTier`

Held in: [`Status.simulator_tier`](#Status.simulator_tier).

- `fast`
- `firmware`
- `realistic`

<a id="Slide"></a>
### `lumascope.Slide`

Held in: [`SimulatedScope.slide`](#SimulatedScope.slide).

The slide a simulated scope is brought up with.

- `cells`
- `ronchi`
- `images`

<a id="StageAxis"></a>
### `lumascope.StageAxis`

Returned by: [`MotionAPI.axis_positions`](#MotionAPI.axis_positions), [`MotionAPI.positions_to_keep`](#MotionAPI.positions_to_keep), [`MotionAPI.target_positions`](#MotionAPI.target_positions).  
Held in: [`MissingPart.axis`](#MissingPart.axis), [`PositionChanged.axis`](#PositionChanged.axis), [`Status.axes`](#Status.axes).  
Taken by: [`MotionAPI.jog_step_um`](#MotionAPI.jog_step_um), [`MotionAPI.positions_to_keep`](#MotionAPI.positions_to_keep), [`MotionAPI.start_jog`](#MotionAPI.start_jog), [`ScopeSession.save_bookmark`](#ScopeSession.save_bookmark), [`ScopeSession.start_go_to_bookmark`](#ScopeSession.start_go_to_bookmark).  
Handed to a callback of: [`MotionAPI.add_position_listener`](#MotionAPI.add_position_listener), [`MotionAPI.remove_position_listener`](#MotionAPI.remove_position_listener).

A stage axis, X, Y or Z: an axis with a position in um.

The axes a position, a jog, a bookmark and a position event name. A
name's spelling is exact: `'x'` is not `'X'`, so each axis has one
spelling in every log and on every wire. Whether this scope has the
axis is `ScopeCapabilities.axes`.

- `X`
- `Y`
- `Z`

<a id="StitchAlgorithm"></a>
### `lumascope.StitchAlgorithm`

Held in: [`DegradedOutput.algorithm`](#DegradedOutput.algorithm), [`DegradedOutput.fallback_from`](#DegradedOutput.fallback_from).

The algorithm that made a mosaic, from the stitch's fallback chain.

A mode tries its registration first (`FAST_FFT_PHASE` for a fast
preview, `QUALITY_LOCAL_NCC` for quality) where the tiles overlap,
then places them by their recorded stage positions
(`STAGE_POSITION`), then by their rank in X and Y
(`SIMPLE_POSITION`). The values are the ones a mosaic's file records.

- `fast_fft_phase`
- `quality_local_ncc`
- `stage_position_stitcher` (`STAGE_POSITION`)
- `simple_position_stitcher` (`SIMPLE_POSITION`)

<a id="StitchMode"></a>
### `lumascope.StitchMode`

Held in: [`Stitch.mode`](#Stitch.mode).

How a stitch registers its tiles.

`QUALITY` registers by bounded local NCC; `FAST_PREVIEW` by bounded
FFT phase correlation. Both place the tiles from the recorded stage
geometry and keep the source pixels. A fast preview's file name carries
the `FastPreview` token; a quality stitch's carries none.

- `quality`
- `fast_preview`

<a id="SupportReportKind"></a>
### `lumascope.SupportReportKind`

Held in: [`SupportReportSaved.report`](#SupportReportSaved.report).

Which ZIP a support request saved: the full support report, or the logs alone.

Each member carries the phrase a sentence names it by and the title
its saved notice is shown under.

- `support_report`
- `logs_zip`

<a id="TimestampSource"></a>
### `lumascope.TimestampSource`

Held in: [`FrameTime.source`](#FrameTime.source).

What a record's time is.

CAMERA_FRAME_START: the frame's start on the camera's own clock (its
    `Timestamp` chunk), mapped onto the host's wall clock through the
    camera's latched clock (`ClockMapping`). On the Baslers it is the
    camera's frame start, for a rolling shutter its first row's; on the
    simulated camera, its exposure's start.
HOST_ARRIVAL: the host's wall clock when the frame arrived from the
    camera: a camera that stamps no ticks or has no latch, or a frame
    that came without its tick.
HOST_WALLCLOCK: the host's wall clock read after the grab returned the
    frame. No longer written: it is what a still saved by `4.0.0-beta`
    states.

- `camera_frame_start`
- `host_arrival`
- `host_wallclock`

<a id="Trendline"></a>
### `lumascope.Trendline`

Held in: [`GraphOptions.trendlines`](#GraphOptions.trendlines).  
Taken by: [`PostProcessingAPI.graph`](#PostProcessingAPI.graph).

The kind of curve a graph's trendline is fitted as.

- `Linear`
- `Quadratic`
- `Exponential`
- `Power`
- `Logarithmic`

<a id="UIMountPoint"></a>
### `lumascope.UIMountPoint`

Taken by: [`UIRegistry.register`](#UIRegistry.register).

Where the host attaches a plugin's widget: the mounts it knows how to attach.

A mount is added when a real consumer needs one, with a widget-shape
contract for that mount.

**Attributes**

- `LEFT_SIDEBAR_ACCORDION`: An item of the left sidebar's accordion; the builder answers a `kivy.uix.accordion.AccordionItem`.

- `left_sidebar.accordion` (`LEFT_SIDEBAR_ACCORDION`)

<a id="VideoPhase"></a>
### `lumascope.VideoPhase`

Held in: [`VideoProgress.phase`](#VideoProgress.phase).

Which part of a video step a `VideoProgress` reports.

- `recording`
- `writing`
- `ended`

<a id="WorkKind"></a>
### `lumascope.WorkKind`

Held in: [`WorkItem.kind`](#WorkItem.kind).

The kinds of work a session reports, one per place work runs.

A run, a recording, a home and a diagnostic are the claim's own kinds,
so a holder's kind is its item's kind.

- `protocol` -- a run, which holds the scope.
- `recording` -- a recording, which holds the scope.
- `home` -- a home, which holds the scope.
- `diagnostic` -- a diagnostic, which holds the scope.
- `recording_finish` -- a recording that has let the scope go, still writing its frames or closing its file.
- `run_video_finish` -- a run's video, still writing its frames or closing its file after its recording ended.
- `run_files` -- a run's images, still being written after the run ended.
- `post_processing` -- a build running on the post-processing lane.
- `post_processing_queued` -- builds waiting to start on the post-processing lane, `left` of them.
- `support_report` -- a support report being written.
- `logs_zip` -- a logs zip being written.
- `plugin_run` -- a plugin's run, from its start to its end.
- `still` -- a still being captured; a summed still counts its frames still to take in `left`.

<a id="ZProjectMethod"></a>
### `lumascope.ZProjectMethod`

Held in: [`ZProject.method`](#ZProject.method).

How a z-stack's slices are reduced to one image, pixel by pixel.

Each value is the word a caller sends (`'Max'`); the member is its
UPPER_CASE spelling in Python (`ZProjectMethod.MAX`). A projection's
file name and derivation record carry the value lower-cased
(`zproj_max`).

- `Min`
- `Max`
- `Average`
- `Median`
- `Sum`
- `StdDev` (`STD_DEV`)

## Outcomes

Every outcome class: its kind, its reasons, whether the same request could succeed later (each reason's cause), and the HTTP status REST answers it with. A notice no member's **Raises** names is only reported: it is never an answer, so it has no status.

<a id="LumascopeError"></a>
### `lumascope.LumascopeError`

Bases `BaseException`. Every outcome class carries its fields.

The root of every exception the scope raises: catch it to catch them all.

**Fields**

- <a id="LumascopeError.reason"></a>`reason`: `str` -- The machine-readable code a client branches on: one of the reasons its class lists under Outcomes, set where the outcome is raised, or the class's one reason.
- <a id="LumascopeError.cause"></a>`cause`: `RefusalCause | None` -- Whether the same request could succeed later: its reason's cause in its class's list; None for a fault and a notice that is only reported.
- <a id="LumascopeError.title"></a>`title`: `str` -- The heading a person reads: its class's one title, or its reason's.
- <a id="LumascopeError.remedy"></a>`remedy`: `RemedyLike | None` -- The `Remedy` that answers this outcome, when one exists; the reporter then shows it as an offer to take it. Set per instance: one reason of a type can have a remedy that its others do not. None for every outcome that has none, whatever its kind.

<a id="AlreadyStartedError"></a>
### `lumascope.AlreadyStartedError`

A refusal; bases `Refusal`, `RuntimeError`.

A start a session makes once was asked of a session that has made it.

A host's lifecycle call, refused before anything is started twice: a
second plugin load would register every plugin again, a second
metrics start would orphan the first schedule as untracked,
forever-ticking events, and a scope's composition wiring, given again,
would point it at a claim or settings its session does not hold. Still
a `RuntimeError`, as it was documented.

**Attributes**

- `reason`: `'plugins_loaded'` -- this session already loaded its plugins; it never loads them again. `'metrics_running'` -- metrics are already running; the host that started them stops them before they start again. `'scope_composed'` -- this scope already belongs to a session, with its settings; it is given them once. `'bring_up_ended'` -- this scope's session has ended its bring-up; it is not configured again, and no write is made as bring-up's.

| Reason | Cause | REST status |
|---|---|---|
| `bring_up_ended` | request | 422 |
| `metrics_running` | state | 409 |
| `plugins_loaded` | request | 422 |
| `scope_composed` | request | 422 |

<a id="ArgumentRefusedError"></a>
### `lumascope.ArgumentRefusedError`

A refusal; bases `Refusal`, `ValueError`.

An argument the scope cannot act on: it breaks a fixed rule, or names an objective no turret slot holds.

Raised by the member that owns the rule, before anything is commanded
or stored, so every caller -- REST, the SDK, the GUI, a run's own
engine -- is refused alike. A `ValueError`, as the bare raises it
replaces were, so a caller catching a bad argument keeps working.

**Attributes**

- `reason`: One of:
  - `'not_offered'` -- a value of a closed set (a `StrEnum`) that is not one of `offered`: not a member, nor a member's plain string, or a member the taker does not take. Values are exact: `'off'` is not `'Off'`.
  - `'not_a_number'` -- a number was needed and the value is not a finite one: NaN, an infinity, a `bool` or not a number at all. Every comparison with NaN is False, so a range check alone passes it.
  - `'plate_frame_axis'` -- a plate coordinate for an axis the plate frame does not define (`offered`: X and Y).
  - `'well_unknown'` -- a well label the selected plate (`labware_id`) does not have.
  - `'out_of_range'` -- a number outside the fixed rule its member holds it to (`takes`, in words: `'at least 0'`, a whole number of at least 1, `'from 0 to 100'`), with `limits` where the rule includes both its ends. A value past the attached hardware's limit is clamped to it and told (`ValueClampedNotice`), not refused.
  - `'channel_unknown'` -- the name is not one of this release's channels (`offered`, the catalog). Names are exact: `'bf'` is not `'BF'`. A channel this model lacks is a name, and is refused as absent hardware, not here.
  - `'no_channel_selected'` -- the member needs a channel and was given None (`offered`, the catalog).
  - `'led_address_unknown'` -- an LED address that is not one of the attached LED board's addresses (`offered`). A `bool` is not an address.
  - `'missing_key'` -- an argument its member reads with the others given was not given, or a dictionary argument lacks a key its member reads; `argument` names it, or the key's path.
  - `'not_read'` -- an argument given where its member does not read it (`takes`: when it is read, in words).
  - `'wrong_kind'` -- an argument, or a value in a dictionary argument, is not of the kind its member reads (`takes`, in words).
  - `'protocol_source_ambiguous'` -- not exactly one of the protocol sources `offered` was given.
  - `'not_a_setting'` -- a dotted path that names no setting. The same fact a write is refused for as `SettingRefusedError('not_a_setting')`; this type says a read asked it.
  - `'has_member'` -- a dotted path to a setting that has a read of its own, named in `member` by its path from the session, so one setting has one read.
  - `'needs_simulated_scope'` -- an argument that exists only on a simulated scope, given for a real one.
  - `'needs_simulated_camera'` -- an argument that exists only on the simulated camera, given for a model simulated with an FX2.
  - `'needs_simulated_firmware'` -- an argument that exists only on the simulated motor firmware (the `firmware` and `realistic` simulator tiers, on a model with an EL-0940 motor board), given for a simulated scope whose motor board, named in `board`, does not run it.
  - `'exposure_not_recorded'` -- a frame the simulated camera holds no exposure record for: one it did not deliver, or one older than the records it keeps.
  - `'not_an_installation'` -- a folder the caller named that holds no settings template, so it is not an LVP installation root.
  - `'binning_size_invalid'` -- a binning label that is not a positive square `NxN`.
  - `'fault_unknown'` -- a simulated fault's board, or a device's hardware ID, that is not one of `offered`: sets this scope's boards and this machine's devices decide.
  - `'fault_bound'` -- a simulated fault's count, fraction or time outside what it takes (`takes`, in words).
  - `'not_injectable_on_board'` -- a simulated fault the board that would present it cannot produce; `argument` names the `scope.simulation` member, `board` the board.
  - `'argument_not_on_board'` -- an argument of a simulated fault the board cannot take; `board` names the board, `takes` what it takes for that argument.
  - `'slot_not_holding_objective'` -- a turret slot given for steps naming an objective the slot does not hold now (`offered`: the slots that hold it).
  - `'objective_in_several_slots'` -- an objective to turn the turret to that two or more slots hold (`offered`: the slots), so no one slot is meant, answered by a turn by slot.
  - `'turret_objectives_unassigned'` -- an objective to turn the turret to that no slot holds (`offered`: the objectives the slots hold, in slot order). The same fact a run is refused for (`ProtocolRunRefusedError`), and answered the same way: assign the objective to its slot and ask again. The scope's state, not the request, so REST answers it 409.
  - `'slot_required'` -- an objective confirmed on a turret scope with no slot named; the confirmation records the glass in a slot.
  - `'gain_range_inverted'` -- auto-gain settings whose `min_gain_db` is above their `max_gain_db`; `value` holds the two.
- `value`: What was given, as given.

`argument`, `offered`, `limits`, `takes`, `board`,
`labware_id` and `member` are published, so a REST problem carries
them beside the words; the client already holds the value it sent.

**Fields**

- <a id="ArgumentRefusedError.argument"></a>`argument`: `str` -- The name of the argument refused.
- <a id="ArgumentRefusedError.board"></a>`board`: `str | None` -- The simulated board, in words, for `'not_injectable_on_board'`, `'argument_not_on_board'` and `'needs_simulated_firmware'`; None otherwise.
- <a id="ArgumentRefusedError.labware_id"></a>`labware_id`: `str | None` -- The `Labware.id` of the plate looked on, for `'well_unknown'`; None otherwise.
- <a id="ArgumentRefusedError.limits"></a>`limits`: `tuple[float, float] | None` -- The lowest and highest value the argument takes, for an `'out_of_range'` whose rule includes both its ends; None otherwise, a rule with one end or an end the value must be past (`'above 0 and at most 1'`) said in `takes` alone.
- <a id="ArgumentRefusedError.member"></a>`member`: `str | None` -- The member to read instead, for `'has_member'`; None otherwise.
- <a id="ArgumentRefusedError.offered"></a>`offered`: `tuple[str | int, ...] | None` -- The values the argument takes, where it takes a list; None otherwise.
- <a id="ArgumentRefusedError.takes"></a>`takes`: `str | None` -- The value the argument takes, in words, for `'out_of_range'`, `'wrong_kind'`, `'fault_bound'` and `'argument_not_on_board'`, and when it is read, for `'not_read'`; None otherwise.

| Reason | Cause | REST status |
|---|---|---|
| `argument_not_on_board` | request | 422 |
| `binning_size_invalid` | request | 422 |
| `channel_unknown` | request | 422 |
| `exposure_not_recorded` | request | 422 |
| `fault_bound` | request | 422 |
| `fault_unknown` | request | 422 |
| `gain_range_inverted` | request | 422 |
| `has_member` | request | 422 |
| `led_address_unknown` | request | 422 |
| `missing_key` | request | 422 |
| `needs_simulated_camera` | request | 422 |
| `needs_simulated_firmware` | request | 422 |
| `needs_simulated_scope` | request | 422 |
| `no_channel_selected` | request | 422 |
| `not_a_number` | request | 422 |
| `not_a_setting` | request | 422 |
| `not_an_installation` | request | 422 |
| `not_injectable_on_board` | request | 422 |
| `not_offered` | request | 422 |
| `not_read` | request | 422 |
| `objective_in_several_slots` | request | 422 |
| `out_of_range` | request | 422 |
| `plate_frame_axis` | request | 422 |
| `protocol_source_ambiguous` | request | 422 |
| `slot_not_holding_objective` | request | 422 |
| `slot_required` | request | 422 |
| `turret_objectives_unassigned` | state | 409 |
| `well_unknown` | request | 422 |
| `wrong_kind` | request | 422 |

<a id="ArgumentTypeRefusedError"></a>
### `lumascope.ArgumentTypeRefusedError`

A refusal; bases `Refusal`, `TypeError`.

An argument whose type its member does not take, refused before the member runs.

Raised by the `@api` door for every caller alike -- the GUI, a
script, a plugin, a member calling another -- from the
member's own annotation, so the body never meets a value of another
type. A `TypeError`, as Python raises for a call it cannot take. The
door judges the type only: a number's range and finiteness, a name's
membership and a dictionary's contents stay their member's. A record
a caller builds for a member (`SimulatedScope`) asks the door's
checks of its own fields as it is built, and raises this for a field.

**Attributes**

- `reason`: `'wrong_argument_type'`.
- `value`: What was given, as given.

**Fields**

- <a id="ArgumentTypeRefusedError.argument"></a>`argument`: `str` -- The name of the argument refused, or of the field.
- <a id="ArgumentTypeRefusedError.declared"></a>`declared`: `str` -- The type the member takes, as its annotation reads.
- <a id="ArgumentTypeRefusedError.member"></a>`member`: `str` -- The member called, as `Class.member`; for a record's field, the record's class.

Reason `wrong_argument_type`: cause request, REST 422.

<a id="AutoGainNotSettledError"></a>
### `lumascope.AutoGainNotSettledError`

A fault; bases `Fault`, `CaptureError`.

Auto-gain locked with no usable exposure or gain from the camera.

The previous settings were kept, so a capture taken with it had no
exposure check.

Reason `auto_gain_not_settled`: no cause, REST 500.

<a id="AutofocusAborted"></a>
### `lumascope.AutofocusAborted`

A subject: never raised itself; bases `Exception`.

An autofocus sweep cut short before it chose a focus.

`except AutofocusAborted` catches every way a sweep is cut short; the
child raised says which, and its kind with it.

<a id="AutofocusFailedError"></a>
### `lumascope.AutofocusFailedError`

A fault; bases `Fault`, `CaptureError`.

An autofocus sweep chose no focus; the stage goes back to where it started.

**Attributes**

- `reason`: `'no_focus_scores'` -- the sweep got no usable focus score (one finite and above zero): none at the end of a pass so far, so nothing aims the next one, or none in the final pass, whose points alone place the focus. A curve's shape is never refused. `'travel_exhausted'` -- a window the sweep reached after it moved the stage reaches past Z's travel; refused before the stage moves there. `'unexpected_error'` -- the sweep raised; its cause is chained.

Reasons `no_focus_scores`, `travel_exhausted`, `unexpected_error`: no cause, REST 500.

<a id="AutofocusLedsHeldError"></a>
### `lumascope.AutofocusLedsHeldError`

A refusal; bases `Refusal`, `AutofocusAborted`.

The sweep's run is live, but another lease on top of the run's holds the LEDs.

Without them the sweep would scan an unlit field and commit a wrong Z,
so it does not start. The run goes on and captures at its fallback Z.

**Attributes**

- `reason`: `'leds_held'`.
- `holder`: The purpose of the lease that holds the LEDs.

Reason `leds_held`: cause state, REST 409.

<a id="AutofocusOutOfTravelError"></a>
### `lumascope.AutofocusOutOfTravelError`

A refusal; bases `Refusal`, `CaptureError`.

An autofocus whose first window reaches past Z's travel, refused before the stage moves.

The window is centered on where Z stands, so the same autofocus started
further from the travel limit runs. A window the sweep reaches later,
after the stage has moved, is `AutofocusFailedError('travel_exhausted')`.

**Attributes**

- `reason`: `'out_of_travel'`.

Reason `out_of_travel`: cause state, REST 409.

<a id="AutofocusRunEnded"></a>
### `lumascope.AutofocusRunEnded`

A quiet outcome; bases `Quiet`, `AutofocusAborted`.

The run a sweep belongs to had ended when the sweep went to take its LEDs.

Recorded, never shown: whatever holds the LEDs now is not that run, and
the run's own end is the report.

**Attributes**

- `reason`: `'sweep_run_ended'`.

Reason `sweep_run_ended`: cause state, REST 409.

<a id="AutofocusStopped"></a>
### `lumascope.AutofocusStopped`

A quiet outcome; bases `Quiet`, `AutofocusAborted`.

The sweep was stopped by its caller: a Stop, the run's cleanup, the app closing.

Recorded, never shown: the run's own end is the report.

**Attributes**

- `reason`: `'sweep_stopped'`.

Reason `sweep_stopped`: cause state, REST 409.

<a id="AutofocusZNotRestoredError"></a>
### `lumascope.AutofocusZNotRestoredError`

A fault; bases `Fault`, `CaptureError`.

Autofocus stopped without a result and could not put a known Z back.

The restore's target was refused, so Z is known, where the sweep parked
it. A restore on a lost Z is not this: the fault that lost Z is told
where it was found, and the run ends on the lost position.

**Attributes**

- `reason`: `'z_left_at_search_position'`.

Reason `z_left_at_search_position`: no cause, REST 500.

<a id="AxisMovingError"></a>
### `lumascope.AxisMovingError`

A refusal; bases `Refusal`, `Exception`.

A position was asked for to be kept while an axis it records is moving.

While an axis moves, the number it answers is the motion monitor's
last poll, behind the board by up to a poll, so a focus, a bookmark or
a step saved then records a place the axis was passing through, real-
looking and never where it stopped. The state and the number are read
in one snapshot, so a move that ends between the two cannot pass a
number taken while it ran.

A moving axis knows its frame and needs only to stop; the user waits,
never homes.

**Attributes**

- `reason`: `'axis_moving'`.
- `axes`: Every moving axis asked for, in the order asked.
- `axis`: The first of them, for callers that map a refusal to a response by a single axis (REST status codes, SDK branches).

Reason `axis_moving`: cause state, REST 409.

<a id="AxisStateUnknownError"></a>
### `lumascope.AxisStateUnknownError`

A refusal; bases `Refusal`, `Exception`.  
Returned by: [`RuntimeState.frame_point_plate`](#RuntimeState.frame_point_plate).

An axis whose position is not known was asked to move, or to be recorded.

Raised by the motion pre-drive gate while any axis of the scope is
UNKNOWN, whichever axis was asked to move: a home failed, the board
vanished mid-move, or a move stalled out. A move against a reference
frame the scope knows is partly gone is never a valid request, so
refusing it discards nothing legitimate and makes the failure loud
instead of letting the stage travel somewhere nobody asked for. Also raised when
a position is about to be saved (a step, a focus, a bookmark) while
an axis does not know where it is: the cached number is the last one
the axis reported, real-looking and no longer true.

Nothing moves past it: the operations that clear the state it guards,
the whole-scope home and the Z home, drive without passing the gate.
The turret home parks Z, which is a move, so it is refused too.

The message names every axis in one sentence, so a refusal of a
several-axis move reads as one.

**Attributes**

- `reason`: `'position_unknown'`; a home answers it (`MotionAPI.start_home`, or the startup motion, `ScopeSession.run_application_session`).

`axes_without_position` is published, so a REST problem carries the
axes beside the words, as a run's `ProtocolRunRefusedError` does.

**Fields**

- <a id="AxisStateUnknownError.axes_without_position"></a>`axes_without_position`: `dict[Axis, AxisState]` -- Every refused axis, mapped to its `AxisState`, in the scope's axis order; never empty.

Reason `position_unknown`: cause state, REST 409.

<a id="BinningSubstitutedNotice"></a>
### `lumascope.BinningSubstitutedNotice`

A notice; bases `Notice`, `Exception`.

The saved binning is one this camera does not offer; bring-up ran at the camera's.

The camera's binning is stored in the saved value's place: the binning
is half of the frame's geometry, and the store holds the pair the
camera delivered.

Reason `binning_substituted`: no cause, reported, never an answer.

<a id="BlockingCallRefusedError"></a>
### `lumascope.BlockingCallRefusedError`

A refusal; bases `Refusal`, `RuntimeError`.

A blocking call was made on a thread it could end up waiting on.

Refused before any wait is made, by where the call was made: its
non-blocking form is the one that thread uses. Still a `RuntimeError`,
as it was documented.

**Attributes**

- `reason`: `'blocking_on_worker'` -- made on an executor's worker, whose own work it may queue behind. `'wait_on_ui_thread'` -- a wait on the UI thread for an operation not yet done, which would hold the window until the operation ends; a done-callback is the UI thread's form. `'blocking_inline'` -- made inside the GUI's inline boundary, whose thread draws the window; `submit_reported` is that call's form. `'swap_in_delivery'` -- a UI dispatcher swap from a callback that dispatcher is delivering, which the swap would wait on.
- `member`: The member that was called.

Reasons `blocking_inline`, `blocking_on_worker`, `swap_in_delivery`, `wait_on_ui_thread`: cause request, REST 422.

<a id="BoardNoReplyError"></a>
### `lumascope.BoardNoReplyError`

A fault; bases `Fault`, `HardwareError`.

A controller board did not answer a command within its timeout.

The board may be busy, unpowered or unplugged; the same command may be
answered when asked again. A motion command that got no answer may or
may not have been taken, and the raise site's words say which.

Reason `board_no_reply`: no cause, REST 500.

<a id="BoardPortFailedError"></a>
### `lumascope.BoardPortFailedError`

A fault; bases `Fault`, `HardwareError`.

The serial port to a controller board failed, or is not open.

A cable or power state: nothing reached the board.

Reason `board_port_failed`: no cause, REST 500.

<a id="BoardReplyUnreadableError"></a>
### `lumascope.BoardReplyUnreadableError`

A fault; bases `Fault`, `HardwareError`.

A controller board answered, and the answer could not be read.

A reply that is not the number or record asked for, or that answers
another command: the board is talking, and what it said cannot be used.

Reason `board_reply_unreadable`: no cause, REST 500.

<a id="BoardReportedError"></a>
### `lumascope.BoardReportedError`

A fault; bases `Fault`, `HardwareError`.

A controller board answered that it could not do what it was asked.

The firmware's own error, a refused status, or a handshake it did not
complete: the board heard the command and said no.

Reason `board_reported_error`: no cause, REST 500.

<a id="BringUpError"></a>
### `lumascope.BringUpError`

A subject: never raised itself; bases `Exception`.

A part of the scope did not come up as it should have; the rest of the scope runs.

Reported, never raised: bring-up goes on without the part, and the
person is told once what is missing and what to do about it. The record
of the bring-up (`ScopeSession.bring_up_record`) keeps the fact for a
client that asks later. The subject its children share, each a fault
naming what did not come up; never built itself.

**Attributes**

- `reason`: The machine-readable code a client branches on, the child's.

<a id="CameraConfigNotAppliedNotice"></a>
### `lumascope.CameraConfigNotAppliedNotice`

A notice; bases `Notice`, `Exception`.

The camera came up without some of its connect-time configuration.

Each step of the configuration is tried whatever an earlier one did, so
the camera runs with the rest applied; the ones it did not take are
named, the image orientation among them when it is one.

**Attributes**

- `not_applied`: The configuration steps the camera did not take, by name.

Reason `camera_config_not_applied`: no cause, reported, never an answer.

<a id="CameraDriverRepairFailedError"></a>
### `lumascope.CameraDriverRepairFailedError`

A fault; bases `Fault`, `Exception`.

The driver step Repair ran as an administrator did not bind the camera.

The step logs every action and every Windows answer, so the words name
its log folder.

Reason `camera_driver_repair_failed`: no cause, REST 500.

<a id="CameraDriverRepairRefusedError"></a>
### `lumascope.CameraDriverRepairRefusedError`

A refusal; bases `Refusal`, `Exception`.

Repair of the Lumascope Classic's driver binding was asked for and cannot run.

Repair runs the installed driver step as an administrator, so it needs
Windows, an installed build that carries the signed package, an
administrator who approves the prompt, the person's yes to Windows'
question whether to install Etaluma's driver, and a binding that needs it.

**Attributes**

- `reason`: `'repair_needs_windows'` -- the computer is not Windows, which alone binds a USB device to a driver. `'repair_needs_installed_build'` -- LumaViewPro is running from source or from a build in `dist`, not from an installation. `'repair_needs_driver_package'` -- the installation is missing the driver step's executable or the Classic driver package. `'no_classic_bindings'` -- the scope reads no Classic USB device, such as a simulated one without an FX2. `'repair_declined'` -- the administrator's prompt was not approved. `'driver_not_accepted'` -- Windows did not take the package: installing it was declined at its question, or Windows refused it. `'driver_already_ours'` -- a camera is up, or every present device is on LumaViewPro's driver, started by Windows.

| Reason | Cause | REST status |
|---|---|---|
| `driver_already_ours` | request | 422 |
| `driver_not_accepted` | state | 409 |
| `no_classic_bindings` | request | 422 |
| `repair_declined` | state | 409 |
| `repair_needs_driver_package` | request | 422 |
| `repair_needs_installed_build` | request | 422 |
| `repair_needs_windows` | request | 422 |

<a id="CameraDriverRepairedNotice"></a>
### `lumascope.CameraDriverRepairedNotice`

A notice; bases `Notice`, `Exception`.

Repair bound the Lumascope Classic to LumaViewPro's driver; the camera connects at the next start.

Reason `camera_driver_repaired`: no cause, reported, never an answer.

<a id="CameraFeatureAbsentNotice"></a>
### `lumascope.CameraFeatureAbsentNotice`

A notice; bases `Notice`, `Exception`.

A camera feature saved on that this camera does not have; it is now saved off.

A camera without high conversion gain or line-noise reduction is at its
standard setting, which is known, so that setting is stored in the saved
value's place, as a substituted binning is.

**Attributes**

- `feature`: The feature, in words (`'high conversion gain'`).

Reason `camera_feature_absent`: no cause, reported, never an answer.

<a id="CameraFirmwareMissingError"></a>
### `lumascope.CameraFirmwareMissingError`

A fault; bases `Fault`, `Exception`.

The firmware file the camera's driver uploads is not in the installation.

The installation is at fault, not the hardware or its cable, so this is
not a `HardwareError`. The words name each place the driver looked.

Reason `camera_firmware_missing`: no cause, REST 500.

<a id="CameraNoAnswerError"></a>
### `lumascope.CameraNoAnswerError`

A fault; bases `Fault`, `HardwareError`.

The camera did not answer a write of one of its settings in time.

An SDK or USB timeout on the access that decides whether the write
happened. The camera is still on the bus and may answer the same write
sent again; whether this one was applied is not known.

Reason `camera_no_answer`: no cause, REST 500.

<a id="CameraNodeNotReadableError"></a>
### `lumascope.CameraNodeNotReadableError`

A refusal; bases `Refusal`, `Exception`.

A camera setting asked for by name is a node the camera has that holds no value to read.

Declined before the value is asked: the camera's node is not a value
node, so nothing broke and a read of it, as sent, never answers.

**Attributes**

- `reason`: The kind of node. `'command'` -- a command, which is executed, never read. `'category'` -- a category, which groups other nodes. `'register'` -- a raw register block, read as bytes, not as a value. `'port'` -- the port the nodes are read through. `'enum_entry'` -- one entry of an enumeration; read the enumeration for its value. `'not_readable_now'` -- a value node the camera does not offer for reading in its present state, as when another setting disables it; it may answer later.
- `name`: The node's name, as asked.
- `node_map`: The map it was asked on.

| Reason | Cause | REST status |
|---|---|---|
| `category` | request | 422 |
| `command` | request | 422 |
| `enum_entry` | request | 422 |
| `not_readable_now` | state | 409 |
| `port` | request | 422 |
| `register` | request | 422 |

<a id="CameraNotAvailableError"></a>
### `lumascope.CameraNotAvailableError`

A fault; bases `Fault`, `BringUpError`.

The camera did not come up; the heading and the advice follow the cause.

**Attributes**

- `reason`: `'port_in_use'` -- the part was found and its port could not be opened, most often because another program holds it. `'not_detected'` -- no driver found the part on USB. These two are the hardware registry's own causes, the LED board's too. `'camera_driver_unavailable'` -- no camera was found, and a camera driver this scope could be using did not load on this installation. `'camera_firmware_missing'` -- the firmware file a Classic's driver uploads to the camera is not installed. `'camera_driver_unusable'` -- Windows has a Classic on no driver, on a package not LumaViewPro's, or on LumaViewPro's and did not start it (a problem code). `'camera_not_initialized'` -- the camera was found and could not be opened, one another application holds included, or did not come up for any other hardware cause before its open. `'camera_setup_failed'` -- the camera was found and opened, and setting it up failed; no cable or other program explains that. `'camera_bring_up_failed'` -- LumaViewPro's own code failed while bringing the camera up; nothing says the camera is at fault.
- `remedy`: Repair (`'repair_camera_driver'`) for a `'camera_driver_unusable'` camera the Session can repair: an installed Windows build carrying the Classic driver package; None otherwise.

Reasons `camera_bring_up_failed`, `camera_driver_unavailable`, `camera_driver_unusable`, `camera_firmware_missing`, `camera_not_initialized`, `camera_setup_failed`, `not_detected`, `port_in_use`: no cause, REST 500.

<a id="CameraReadFailedError"></a>
### `lumascope.CameraReadFailedError`

A fault; bases `Fault`, `HardwareError`.

The camera did not answer a read of one of its values, or a probe of one.

The words carry the SDK's own text, for the log; the person reads its
type's sentence of what failed and what to do.

Reason `camera_read_failed`: no cause, REST 500.

<a id="CameraSettingRejected"></a>
### `lumascope.CameraSettingRejected`

A fault; bases `Fault`, `Exception`.

The camera driver rejected a state-changing setting apply.

Raised by CameraAPI setters (frame size, binning, image mode, gain,
exposure) when a LIVE driver refuses the apply -- distinct from a
camera that is not there, before or during the write, which is refused
as `HardwareCommandRefusedError('not_connected')`. Success is observed by receiving the
applied/delivered value, failure by this raise, so a caller cannot
record a rejected apply as applied by forgetting to check a return code.

A driver's `CameraWriteFailedError` reaches a caller as this,
`'camera_rejected'`, chained from it.

A fault, not a refusal: the camera did not take a value it should
have, and the words say so. They are written for the person, so the
one reporter shows them where the flight stops; no setter logs or
notifies it.

**Attributes**

- `reason`: `'camera_rejected'` -- the camera refused the write, or its driver raised from it. `'camera_no_answer'` -- the camera did not answer the write, sent twice, so whether it took it is not known. `'camera_read_failed'` -- a read the write needs failed, so the setting was not written and the camera keeps its previous value of it. The setting is in `setting` and in the words.

`setting`, `requested` and `in_effect` are published, so a REST
problem carries them. A value is a number, a frame size's
`{'width', 'height'}`, a pixel format or a mode's name, or a toggle's
flag.

**Fields**

- <a id="CameraSettingRejected.in_effect"></a>`in_effect`: `float | int | str | bool | dict[str, int] | tuple[float | int | str | bool | dict[str, int] | None, ...] | None` -- For `'camera_rejected'`, the value the camera holds for the setting, read from it after the refusal (a write of several nodes may have landed some); None when that read failed, for a setting no driver reads back, and for the other reasons. A tuple, in `requested`'s order, on a combined refusal.
- <a id="CameraSettingRejected.requested"></a>`requested`: `float | int | str | bool | dict[str, int] | tuple[float | int | str | bool | dict[str, int] | None, ...] | None` -- The value the caller asked for.
- <a id="CameraSettingRejected.setting"></a>`setting`: `str` -- Machine-readable setting name (e.g. 'frame_size').

Reasons `camera_no_answer`, `camera_read_failed`, `camera_rejected`: no cause, REST 500.

<a id="CameraSettingUnsupportedError"></a>
### `lumascope.CameraSettingUnsupportedError`

A refusal; bases `Refusal`, `ValueError`.

A camera setting this camera does not offer was asked for.

Declined before anything reaches the camera: the value is outside the
list the camera itself reports (its binning factors), so nothing
broke and the person can pick one it offers. A `ValueError` too,
for a caller that treats it as the bad argument it is.

**Attributes**

- `reason`: Machine-readable refusal code, `'<setting>_unsupported'`. `'auto_gain_unsupported'` -- this camera has no automatic gain to turn on. `'auto_exposure_unsupported'` -- this camera has no automatic exposure to turn on. `'binning_unsupported'` -- the binning size is not one this camera reports. `'black_level_unsupported'` -- this camera has no black level setting. `'high_conversion_gain_unsupported'` -- this camera has no high conversion gain. `'line_noise_reduction_unsupported'` -- this camera has no line noise reduction to turn on. `'camera_node_unsupported'` -- this camera has no named settings to read by name (a Classic's, the simulated camera's).
- `setting`: Machine-readable setting name (e.g. 'binning').
- `requested`: The value asked for.
- `offered`: The values the camera reports it supports.

Reasons `auto_exposure_unsupported`, `auto_gain_unsupported`, `binning_unsupported`, `black_level_unsupported`, `camera_node_unsupported`, `high_conversion_gain_unsupported`, `line_noise_reduction_unsupported`: cause request, REST 422.

<a id="CameraSetupFailedError"></a>
### `lumascope.CameraSetupFailedError`

A fault; bases `Fault`, `HardwareError`.

The camera was found and opened, and setting it up failed. The words
name the step and the library's error.

Reason `camera_setup_failed`: no cause, REST 500.

<a id="CameraStopStalledNotice"></a>
### `lumascope.CameraStopStalledNotice`

A notice; bases `Notice`, `Exception`.

The camera took far longer to stop streaming than any exposure explains.

Told once a session, by the imaging API's stream check, the first time
the session's longest stop of the camera outlasts its maximum exposure
by the check's margin, and kept on
`Status.slow_camera_stop` for a client that was not listening. The
change that stopped the camera completed; every frame-size, binning or
pixel-format change stops it again, and on a camera that stalls once each
may take as long. The words name no cause: the driver measured only how
long the stop took.

**Attributes**

- `stop`: The stop told (`SlowCameraStop`): how long it took, and whether the camera is reset when LumaViewPro connects to it, which decides what the words say clears it.

Reason `camera_stop_stalled`: no cause, reported, never an answer.

<a id="CameraStreamStalledError"></a>
### `lumascope.CameraStreamStalledError`

A fault; bases `Fault`, `CaptureError`.

The camera stopped delivering frames while it was not known to be removed.

A camera's link or grab loop can stall without the device being removed:
it reports itself connected and grabbing, and no frame arrives. Nothing
is waiting on the stream when that happens, so the imaging API reports it
when its stream check sees the frame count stand still for ten times the
longest exposure the camera may be using (the sensor's maximum while the
exposure is unknown), and never less than 5 s. A pulled cable meets the same
check first when its driver reports the removal later than that (the IDS
SDK reports it seconds after the pull), so the words never say the camera
is still connected.

**Attributes**

- `seconds`: How long no new frame had arrived when the stall was seen.

Reason `camera_stream_stalled`: no cause, REST 500.

<a id="CameraStreamStartFailedError"></a>
### `lumascope.CameraStreamStartFailedError`

A fault; bases `Fault`, `HardwareError`.

The stream's own set-up on an opened camera failed. The words carry
the library's text.

Reason `camera_stream_start_failed`: no cause, REST 500.

<a id="CameraUsbDriverUnusableError"></a>
### `lumascope.CameraUsbDriverUnusableError`

A fault; bases `Fault`, `HardwareError`.

The camera's USB device is not on LumaViewPro's driver, started by Windows.

Windows binds each of the Lumascope Classic's two USB identities to a
driver on its own; a device with none, on another package, or on ours
and not started (a problem code) is refused however it is cabled, so a
package installed later that takes an identity is caught here and taken
back by Repair. The words name the device, the driver it is bound to,
and Windows' problem code.

Reason `camera_usb_driver_unusable`: no cause, REST 500.

<a id="CameraUsbLookupFailedError"></a>
### `lumascope.CameraUsbLookupFailedError`

A fault; bases `Fault`, `HardwareError`.

The system's lookup of the camera's USB device itself failed.

Not an absence: the lookup did not complete, so whether the device is
there is not known. The words name the call and its error code.

Reason `camera_usb_lookup_failed`: no cause, REST 500.

<a id="CameraUsbNotFoundError"></a>
### `lumascope.CameraUsbNotFoundError`

A fault; bases `Fault`, `HardwareError`.

No USB device the camera driver can stream from answers to its identity.

On Windows: none bound to WinUSB, which is what the stream opens.
The words carry the identity and the system's own text.

Reason `camera_usb_not_found`: no cause, REST 500.

<a id="CameraUsbOpenFailedError"></a>
### `lumascope.CameraUsbOpenFailedError`

A fault; bases `Fault`, `HardwareError`.

The camera's USB device was found and could not be opened or set up
for streaming. The words name the call and its error code.

Reason `camera_usb_open_failed`: no cause, REST 500.

<a id="CameraWriteFailedError"></a>
### `lumascope.CameraWriteFailedError`

A fault; bases `Fault`, `HardwareError`.

The camera refused or did not take a write of one of its settings.

The words carry the SDK's own text, for the log; the person reads its
type's sentence of what failed and what to do.

Reason `camera_write_failed`: no cause, REST 500.

<a id="CaptureError"></a>
### `lumascope.CaptureError`

A subject: never raised itself; bases `Exception`.

Image capture, save or processing.

**Attributes**

- `reason`: Machine-readable failure code for callers that map failures to responses (REST status codes, UI branches). Without it a caller has to regex the prose to tell a timeout from a failed merge from a camera that returned nothing.

`reason` is required rather than defaulted. A default would let a
new raise site stay untyped while every caller still had to guess
which raises carry a usable code and which carry a placeholder.

`title` is the heading the reporter shows above the message, which is
written for the person. It is each child's, read from its own table; the
subject has none, as it has no kind.

<a id="CaptureFailedError"></a>
### `lumascope.CaptureFailedError`

A fault; bases `Fault`, `CaptureError`.

A capture or a recording was attempted and produced nothing.

Raised by `capture_still` and the engineering grab for a capture that
got no frame, and by `capture_still` for one whose frame's record could
not be read; a camera that is not there is refused instead
(`HardwareCommandRefusedError`, `'not_connected'`).

**Attributes**

- `reason`: One of:
  - `'no_frame'` -- the camera delivered no new frame within its grab window, whether the capture was draining, grabbing or waiting for a sum's next frame.
  - `'deadline_expired'` -- the scope's state kept changing for longer than the capture's budget.
  - `'chunk_rejected'` -- frames came, but none was exposed at the `source` setting asked.
  - `'no_fresh_frame'` -- frames came, but none within the capture's bound counted for the `source` change: each was exposed, by its source's rule, before that change reached it.
  - `'record_read_failed'` -- a frame came, but the camera did not answer a read its record needs (the gain, exposure or black level), so it was not kept; chained from the `CameraReadFailedError`.
  - `'unknown_save_encoding'` -- a frame was handed an encoding no writer knows, which the program, not the person, got wrong.

**Fields**

- <a id="CaptureFailedError.source"></a>`source`: `FrameValiditySource | None` -- The source the capture failed for: for `'chunk_rejected'` the setting no frame matched, `EXPOSURE` or `GAIN`; for `'no_fresh_frame'` the change no frame came after (`Z_MOVE`, `LED`); None otherwise.

Reasons `chunk_rejected`, `deadline_expired`, `no_frame`, `no_fresh_frame`, `record_read_failed`, `unknown_save_encoding`: no cause, REST 500.

<a id="CaptureLocationError"></a>
### `lumascope.CaptureLocationError`

A refusal; bases `Refusal`, `Exception`.

The capture location cannot hold a new output directory.

The location's state, not the request: a drive is plugged back in, a
folder made writable, old captures moved away, and the same capture
may then succeed.

**Attributes**

- `reason`: `'capture_location_unusable'` -- the location is missing, is not a folder, or refused the new directory; `'names_exhausted'` -- the name and every numbered variant are taken.

Reasons `capture_location_unusable`, `names_exhausted`: cause state, REST 409.

<a id="CapturePositionNotRecordedNotice"></a>
### `lumascope.CapturePositionNotRecordedNotice`

A notice; bases `Notice`, `Exception`.

A still was saved, without its well or position, because X or Y is unknown.

Reason `position_not_recorded`: no cause, reported, never an answer.

<a id="CatalogNameRefusedError"></a>
### `lumascope.CatalogNameRefusedError`

A refusal; bases `Refusal`, `ConfigError`.

A labware, objective or scope model name the installation's catalog does not hold.

Raised by the catalog's lookup -- `Lumascope.labware` for a plate,
`Lumascope.objective` for an objective, `ScopeSession.select_model`'s
for a scope model -- before anything is stored, so every door that names
one is refused alike. A scope model is also refused at bring-up when the
scope is to be built as a model the catalog does not list. A
`ConfigError`, because the same check reads a stored setting at
bring-up and the callers that recover from a bad stored name catch that
type.

The catalog is the installation's, fixed for the process, so the same
name is refused every time it is sent.

**Attributes**

- `reason`: `'labware_unknown'` -- the labware name is no plate in the labware catalog. `'objective_not_in_catalog'` -- the objective name is no key of the objective catalog. `'model_unknown'` -- the model is none the scope catalog lists: with no board naming its own, the model is a scope's whole description (its axes, channels and optics), so one the catalog lacks would bring a scope up with none of them.
- `value`: What was given, as given.

`argument` and `offered` are published, so a REST problem carries
them beside the words. The run's `ProtocolRunRefusedError` names the
same fact for a protocol's steps; `argument` is on this type only.

**Fields**

- <a id="CatalogNameRefusedError.argument"></a>`argument`: `str` -- Where the name came from, so the person who gave it can find it: the owner's parameter (`labware_id`, `objective_id`, `model`), or, for a model met at bring-up, the stored setting `microscope` or the `simulated` scope `ScopeSession.create` was handed.
- <a id="CatalogNameRefusedError.offered"></a>`offered`: `tuple[str, ...]` -- The catalog's keys, in the catalog's order.

Reasons `labware_unknown`, `model_unknown`, `objective_not_in_catalog`: cause request, REST 422.

<a id="CellCountScaleDroppedNotice"></a>
### `lumascope.CellCountScaleDroppedNotice`

A notice; bases `Notice`, `Exception`.

A method file saved before the count read each image's own scale.

Every such file carries the old default of 1.0 pixels per um, which
described no image, so the load drops it and the count measures each
image at its own scale. A person who meant 1.0 types it again.

Reason `cell_count_scale_dropped`: no cause, reported, never an answer.

<a id="ChannelBlockSupersededNotice"></a>
### `lumascope.ChannelBlockSupersededNotice`

A notice; bases `Notice`, `Exception`.

The motor board carries the old Layers block, which is no longer read.

The unit's channels and filterset are its model's. A board's own channels
are its `Channels` block, beside its `Filterset`.

Reason `channel_block_superseded`: no cause, reported, never an answer.

<a id="ChannelBlockUnusableNotice"></a>
### `lumascope.ChannelBlockUnusableNotice`

A notice; bases `Notice`, `Exception`.

The motor board's Channels block cannot be used, so the scope has no channels.

The block describes one filter assembly, so a block that contradicts
itself is not read in part: no row can be trusted over another.

Reason `channel_block_unusable`: no cause, reported, never an answer.

<a id="ChannelRowsSkippedNotice"></a>
### `lumascope.ChannelRowsSkippedNotice`

A notice; bases `Notice`, `Exception`.

Rows of the motor board's Channels block that could not be read; the rest are the scope's.

One notice names every skipped row, as one load's replaced settings are
one notice.

**Attributes**

- `skipped`: Each skipped row's key and why it was not read.

Reason `channel_rows_skipped`: no cause, reported, never an answer.

<a id="ChannelSettingCappedNotice"></a>
### `lumascope.ChannelSettingCappedNotice`

A notice; bases `Notice`, `Exception`.

Saved channel gains, exposures or currents outside this scope's range; each runs at the limit.

The saved value is the person's intent and is kept: a camera or an LED
board that can reach it applies it again. One notice names every capped channel value
one bring-up found, as `StoredSettingReplacedNotice` names every
replaced one, since the notification center shows one notice of a kind
at a time.

**Attributes**

- `capped`: `(channel, setting, stored, applied)` for each capped value: the channel, `'gain_db'`, `'exposure_ms'` or `'illumination_ma'`, the saved value and the limit it runs at, the camera's or the LED board's.

Reason `channel_setting_capped`: no cause, reported, never an answer.

<a id="ClaimStillLentError"></a>
### `lumascope.ClaimStillLentError`

A fault; bases `Fault`, `RuntimeError`.

A diagnostic's block ended with a run it lent its claim to still live.

The diagnostic's end waited for the run and the run outlived the wait,
so the claim stays with the run and is released when the run ends: the
scope is not free yet. Raised at the block's end when the block ended
cleanly; reported once when the block raised, so the block's own
exception is the one its caller receives. Still a `RuntimeError`, as
it was documented.

**Attributes**

- `timeout_s`: How long the end waited for the run.

Reason `claim_still_lent`: no cause, REST 500.

<a id="CompositeFailedError"></a>
### `lumascope.CompositeFailedError`

A fault; bases `Fault`, `CaptureError`.

A run's composite was not merged; the run's own images stand.

Its reasons are its own: what the run ended with, or what the merge
raised, is a field, since each is another vocabulary's string.

**Attributes**

- `reason`: `'run_not_completed'` -- the run ended before a composite was made. Otherwise the run's `MergeReason`, why the merge produced no file: `'no_run_dir'` -- the run has no folder to merge from. `'no_composite_config'` -- the run carries no composite thresholds. `'merge_failed'` -- the merge finished without writing a file. `'merge_error'` -- the merge failed. `'merge_not_started'` -- the merge did not start. `'cleanup_error'` -- the run's cleanup failed while it settled the run's outcome.

**Fields**

- <a id="CompositeFailedError.merge_failure"></a>`merge_failure`: `str | None` -- The reason of the outcome the merge failed with, for `'merge_error'` when it had one; otherwise None.
- <a id="CompositeFailedError.run_ending"></a>`run_ending`: `str | None` -- The run's ending reason, for `'run_not_completed'`; otherwise None.

Reasons `cleanup_error`, `merge_error`, `merge_failed`, `merge_not_started`, `no_composite_config`, `no_run_dir`, `run_not_completed`: no cause, REST 500.

<a id="ConfigError"></a>
### `lumascope.ConfigError`

A subject: never raised itself; bases `Exception`.

The application's configuration or settings.

Its children's words are written for the person unless a child says
otherwise.

<a id="ConfigReadError"></a>
### `lumascope.ConfigReadError`

A fault; bases `Fault`, `HardwareError`.

The board's per-unit config could not be READ (no answer, or an
unparseable payload), or a value in it is not one the field can hold
(an optics value that is not a number).

Distinct from a board that answers with an empty or minimal config:
after a failed read the per-unit values may exist on the board but
are unavailable, so consumers that would trust "no per-unit value
present" need to know the difference or they silently serve another
source's answer for a unit that has its own.

Reason `config_unread`: no cause, REST 500.

<a id="ConfigurationDefectError"></a>
### `lumascope.ConfigurationDefectError`

A fault; bases `Fault`, `ConfigError`.

The program, the installation or the scope's composition broke a configuration contract.

Not the request's and not the scope's state: no caller can change what it
sent to make it succeed, so it is a fault, never a refusal. Raised where
a value every door has already judged arrives unjudged, where a scope is
used before it is composed, or where the installation lacks what the
release ships. Its words are a developer's, kept in the log, except where
the reason's are written for the person.

**Attributes**

- `reason`: `'settings_not_prepared'` -- a capture configuration names an output format this build does not write, so the stored image output format was never judged by the settings' preparation. `'composite_thresholds_missing'` -- a composite was asked for without a brightness threshold for every fluorescence channel it blends. `'composite_threshold_out_of_range'` -- a composite's brightness threshold is not a number from 0 to 100 percent. `'capture_config_inconsistent'` -- a capture configuration's capture depth and save encoding do not match its image mode. `'tail_id_mode_unknown'` -- a file name was asked for with a tail id mode the namer does not implement. `'labware_not_given'` -- an image's record was written with no labware to state. `'channels_unresolved'` -- this scope's channels could not be resolved from its model, so no channel can be acted on. `'scope_not_composed'` -- a scope that no session has bound was used for work that reads or saves settings. `'zstack_reference_unchecked'` -- a Z-stack's position reference is none of top, center and bottom. `'route_shadowed'` -- a Session member has the name of one of the REST server's own routes, so a client could not reach it. `'record_schemas_differ'` -- a record is described one way as an argument and another as an answer, so its one published schema would describe what the server does not do.

Reasons `capture_config_inconsistent`, `channels_unresolved`, `composite_threshold_out_of_range`, `composite_thresholds_missing`, `labware_not_given`, `record_schemas_differ`, `route_shadowed`, `scope_not_composed`, `settings_not_prepared`, `tail_id_mode_unknown`, `zstack_reference_unchecked`: no cause, REST 500.

<a id="ControlSessionRefusedError"></a>
### `lumascope.ControlSessionRefusedError`

A refusal; bases `Refusal`, `Exception`.

Control of the scope was not taken or used: someone else's work holds it.

Raised when a control session is asked for while
another one is held, while an activity holds the scope, while a setting
or file write is still under way, or while work that has let the scope
go is still finishing -- so a client never takes the scope over the
operator's work, or over a write half done. While a session is held,
it is the one refusal of anything asked for by anyone but the
holder (`'control_session_held'`): a guarded write (a setting, a
file), a command on a hardware lane, and the start of a run, a
recording, a diagnostic or a home. Raised too for a request naming a control
session that is not the live one: it was ended, or never was. Nothing
was taken or written.

**Attributes**

- `reason`: `'control_session_held'` -- a control session is held, and the request is not its holder's. `'write_in_flight'` -- a setting or a file is still being written, so control is not taken over it half done. `'control_session_ended'` -- the request names a control session that is not the live one: it has ended, or was never issued. `'exclusive_activity_running'` (an activity holding the scope, or a run or a recording still ending after it let the scope go, which occupies it as it did while it held it), `'files_writing'` and `'files_writing_stalled'` (a finished run's images or video still being written), and `'post_processing_running'` (a build), are `ProtocolRunRefusedError`'s to explain.
- `remedy`: The file writer's recovery, for `'files_writing_stalled'`; else None.

`holder`, `holder_trigger` and `control_session` are published.

**Fields**

- <a id="ControlSessionRefusedError.control_session"></a>`control_session`: `str | None` -- The name of the control session that holds, for `'control_session_held'`; None otherwise.
- <a id="ControlSessionRefusedError.holder"></a>`holder`: `Holder | None` -- The kind of activity holding the scope, for `'exclusive_activity_running'`; None otherwise.
- <a id="ControlSessionRefusedError.holder_trigger"></a>`holder_trigger`: `Caller | None` -- Who holds the scope: the control session's taker, or the holding run's starter (`'gui'`, `'rest'`, `'api'`); None when neither is known.

| Reason | Cause | REST status |
|---|---|---|
| `control_session_ended` | request | 422 |
| `control_session_held` | state | 409 |
| `exclusive_activity_running` | state | 409 |
| `files_writing` | state | 409 |
| `files_writing_stalled` | state | 409 |
| `post_processing_running` | state | 409 |
| `write_in_flight` | state | 409 |

<a id="DiagnosticRefusedError"></a>
### `lumascope.DiagnosticRefusedError`

A refusal; bases `Refusal`, `Exception`.

A diagnostic could not take the scope: another activity holds it.

Raised by `ScopeSession.diagnostic_claim()` when a run, a recording, a
home or another diagnostic already holds the scope;
a control session held by someone else refuses it with
`ControlSessionRefusedError`, as it does every lane. A diagnostic drives the
hardware directly (homes, LED modes, forced grabs), so it runs only on a
scope nothing else is using, and a caller told why can wait for the
holder or stop it. Nothing was committed.

**Attributes**

- `reason`: Machine-readable refusal code for callers that map refusals to responses (REST status codes, SDK branches): `'exclusive_activity_running'`, as `ProtocolRunRefusedError` explains it.
- `message`: One-sentence user-facing refusal body.

`holder` and `holder_trigger` are published.

**Fields**

- <a id="DiagnosticRefusedError.holder"></a>`holder`: `Holder | None` -- The activity kind holding the claim at refusal time.
- <a id="DiagnosticRefusedError.holder_trigger"></a>`holder_trigger`: `Caller | None` -- Who started the holding run (`'gui'`, `'rest'`, `'api'`) when the holder is a run; None otherwise.

Reason `exclusive_activity_running`: cause state, REST 409.

<a id="DriverNotLiveError"></a>
### `lumascope.DriverNotLiveError`

A fault; bases `Fault`, `RuntimeError`.

A driver selected by name constructed, but its hardware is not live.

Reason `driver_not_live`: no cause, REST 500.

<a id="DuplicateCaptureFilenamesNotice"></a>
### `lumascope.DuplicateCaptureFilenamesNotice`

A notice; bases `Notice`, `Exception`.

A loaded protocol has steps that would save to the same file name.

The file still loads, so the steps can be renamed in the app; the run is
refused at start until each step's file name is unique.

Reason `duplicate_capture_filenames`: no cause, reported, never an answer.

<a id="ExposureAtMaximumNotice"></a>
### `lumascope.ExposureAtMaximumNotice`

A notice; bases `Notice`, `Exception`.

Auto-gain reached its exposure ceiling and its gain limit, and the
scene was still too dark.

The setting keeps the ceiling; the person can add light or raise either
limit.

Reason `exposure_at_maximum`: no cause, reported, never an answer.

<a id="ExposureAtMinimumNotice"></a>
### `lumascope.ExposureAtMinimumNotice`

A notice; bases `Notice`, `Exception`.

Auto-gain settled at or below the channel's usable exposure floor.

The setting keeps the floor, since it cannot hold the raw value.

Reason `exposure_at_minimum`: no cause, reported, never an answer.

<a id="FalsifyingChangeInFlightError"></a>
### `lumascope.FalsifyingChangeInFlightError`

A refusal; bases `Refusal`, `Exception`.

A recording was asked for while a write that would falsify it runs.

Raised by `try_claim(WorkKind.RECORDING)`. A recording writes nothing to a
lane, so unlike a run it does not queue behind a turret or frame change
already under way: started then, its first frames would record the
change and its file would claim the settings it read before it. The
change ends, and the same start may then succeed.

**Attributes**

- `reason`: `'falsifying_change_in_flight'`.

Reason `falsifying_change_in_flight`: cause state, REST 409.

<a id="Fault"></a>
### `lumascope.Fault`

The fault kind; bases `LumascopeError`.

Something was attempted and failed.

A fault's words are a developer's unless its type says they are written
for the person: the reporter then shows them, and otherwise shows its
type's one sentence of what failed and what to do, and keeps the words
in the log. Its reasons map to no cause: a fault answers 500 whatever
was asked.

<a id="FileWriterNotStuckError"></a>
### `lumascope.FileWriterNotStuckError`

A refusal; bases `Refusal`, `Exception`.

File-writer recovery was asked for while nothing is stuck.

Recovery discards the images still waiting to be written, so it runs
only when the write in flight has stopped making progress. A writer that
is behind but moving finishes on its own; discarding its images then
would be data loss for nothing.

**Attributes**

- `reason`: `'file_writer_not_stuck'`.
- `pending`: The writes still outstanding when asked.

Reason `file_writer_not_stuck`: cause state, REST 409.

<a id="FileWriterReplacedError"></a>
### `lumascope.FileWriterReplacedError`

A fault; bases `Fault`, `CaptureError`.

The file writer was replaced while this write ran, and nobody waits for it now.

Given to whoever waited on the write that held the file writer when its
recovery replaced it. The stuck write may still finish and leave its
file; nothing will say when.

Reason `file_writer_replaced`: no cause, REST 500.

<a id="FileWriterStalledError"></a>
### `lumascope.FileWriterStalledError`

A fault; bases `Fault`, `CaptureError`.

A finished run's file writer stopped making progress on one of its files.

Nobody is waiting on a run's files once it has ended, so the run engine
reports the stall when it sees it, offering the recovery that answers it.
The run refusal for the same stall makes the same offer: the sentences
and the remedy below are the one wording of both.

**Attributes**

- `remedy`: Recovering the file writer, which gives up on the unsaved images.

Reason `file_writer_stalled`: no cause, REST 500.

<a id="FocusKeptNotice"></a>
### `lumascope.FocusKeptNotice`

A notice; bases `Notice`, `Exception`.

An Autofocus All Steps scan ended before it finished: how many steps keep the focus it found.

Told once, by the run's focus write, when the scan was stopped or
failed partway. Each step whose autofocus found a focus keeps it; a step
not reached, or whose autofocus found nothing, keeps its Z. A scan whose
write was refused because the protocol's steps changed is told that
refusal instead ('Focus Not Saved').

**Attributes**

- `focused`: The steps that keep a focus the scan found, a z-stack's slices each counted.
- `steps`: The protocol's steps.

Reason `focus_kept`: no cause, reported, never an answer.

<a id="FocusNotSavedError"></a>
### `lumascope.FocusNotSavedError`

A refusal; bases `Refusal`, `ConfigError`.

A channel's saved focus was asked for, and none was ever saved.

A channel with no saved focus is imaged at the stage's current Z when a
step is built for it, so there is no height to go to; answering with a
stored placeholder is what sent every such channel to one fixed height.

**Attributes**

- `reason`: `'focus_not_saved'`; `ScopeSession.set_channel_settings` saves one, as its `focus_z_um`.
- `channel`: The channel asked about.

Reason `focus_not_saved`: cause state, REST 409.

<a id="FocusNotWrittenError"></a>
### `lumascope.FocusNotWrittenError`

A refusal; bases `Refusal`, `ProtocolError`.

The focus a scan found was not written, because the protocol's steps changed under it.

Reported when an autofocus scan of a protocol's steps ends and the
protocol it writes its focus into no longer has the steps the scan
focused: a different number of them, or a step at a different position,
channel or objective. Each focused Z belongs to the
step it was found at, so writing it into a different step would give that
step a focus nobody measured. The protocol is left unchanged; scanning
again focuses the steps it has now.

**Attributes**

- `reason`: `'focus_not_written'`.
- `difference`: What no longer matches, in the words the person reads.

Reason `focus_not_written`: cause state, REST 409.

<a id="FrameDepthError"></a>
### `lumascope.FrameDepthError`

A fault; bases `Fault`, `Exception`.

A frame carries a payload value above its declared significant-bits depth.

The downconvert to 8-bit scales against `significant_bits` -- the meaningful
payload range the frame was captured under. A pixel larger than that range is
a depth-contract violation: the significant-bits value is wrong for the data.
Raised explicitly so the failure is loud and typed regardless of the
downconvert arithmetic underneath -- a value-indexed LUT happens to raise
IndexError today, but a scale-and-clip converter would silently map the
over-range frame to white instead.

**Attributes**

- `value`: The offending pixel value.
- `significant_bits`: The declared depth it exceeded.

Reason `frame_depth_exceeded`: no cause, REST 500.

<a id="FrameHandlerRemovedError"></a>
### `lumascope.FrameHandlerRemovedError`

A refusal; bases `Refusal`, `Exception`.

The API stopped calling a frame handler that kept failing or kept running too long.

Nothing raises it: the frame thread that removes the handler has no
caller to raise to, so it is built to be reported. A refusal -- the API
declining to go on calling the handler, which the plugin's author can fix
-- so it is shown as a warning and logged without a traceback.

**Attributes**

- `name`: The handler's display name.
- `reason`: `'over_budget'` -- it ran past the per-frame budget for the drop count of frames in a row; `'raised'` -- it raised for the drop count of frames in a row, the first of them named in the words.

Reasons `over_budget`, `raised`: cause state, REST 409.

<a id="FrameRefittedNotice"></a>
### `lumascope.FrameRefittedNotice`

A notice; bases `Notice`, `Exception`.

The saved frame is not one this scope delivers; bring-up ran the frame the API gives.

That frame is the saved one floored to the camera's alignment, raised to
its minimum and capped at the scope's maximum, as a binning change
derives one. It is stored in the saved frame's place, as the
substituted binning is, so the next bring-up has nothing to refit.

Reason `frame_refitted`: no cause, reported, never an answer.

<a id="HardwareCommandRefusedError"></a>
### `lumascope.HardwareCommandRefusedError`

A refusal; bases `Refusal`, `Exception`.  
Returned by: [`RuntimeState.frame_point_plate`](#RuntimeState.frame_point_plate).  
Held in: [`OpticsStatus.field_of_view`](#OpticsStatus.field_of_view).

A hardware command was refused: something else has the scope, the lane is closed, or nothing is connected to take it.

Raised to whoever made the command -- a public hardware member (LED,
camera and motion commands), a raw task on a lane, the Session's
objective writers -- and never dropped: a command refused without a
raise reaches no hardware and reports success. While a run, a
diagnostic or a home holds the scope, a lane refuses any task not made under
the holder's taking with this; so do the run's own executor fences,
which cannot say who closed them. While a control session is held, a
lane refuses any task not made for its holder with
`ControlSessionRefusedError`, as a guarded write is refused.

The Session's objective writers (select, slot assign and slot clear)
raise it too while a run, a diagnostic or a home holds the scope: the run
stamps the active objective's scale into each capture, so a change
mid-run is a command against the run's hardware state. The Session's
scale bar setter (`set_scale_bar_enabled`) raises it while a run, a diagnostic,
a home or a recording holds the scope, since a run's stills are drawn
under the setting it started with.

A motion or LED command for hardware the scope does not have raises it
too, and `missing` names the part: `'not_connected'` when the model
has a motor controller and none is connected, whose remedy is the cable
and a restart, or when no LED controller is connected; `'axis_absent'` when the
scope does not have the motion part -- a Z-only scope asked for X, a
scope with no turret asked for one, a manual scope asked for any
motion; `'not_on_this_scope'` when it does not have another part -- an
LS560 asked to light Ex589, a motor controller without fan control asked
to drive the fan. Nothing was driven. So does a move whose drive needs a
position the controller did not report (`'position_unread'`): the
relative base, or Z for the backlash approach. Nothing was driven and
the axis keeps its state.
So does a move or a home the stage's own interlock refused before
anything moved: `'lid_open_before_motion'`, the lid is open, or
`'stage_unpowered_before_motion'`, the stage has no power; the refused
axis is where it was, its position known.
A capture asked of a camera that is connected but not streaming is
refused `'camera_not_streaming'`: nothing can deliver its frame.

A declined request, not a fault, so it is a `Refusal`: the lane shows
it as a warning in its own words and logs one line without a
traceback. The message is written for the person at the scope and
names the holder; `reason` and `member` are for code that maps a
refusal to a response (REST status codes, SDK branches) and for the
log.

**Attributes**

- `reason`: Machine-readable refusal code. `'exclusive_activity_running'`, `'not_connected'`, `'camera_not_streaming'`, `'lid_open_before_motion'` and `'stage_unpowered_before_motion'` are explained by `ProtocolRunRefusedError`, which carries them as the same fact. Of the commands, only a home is refused `'stage_unpowered_before_motion'`: a move is not checked against the stage's power. `'capture_in_flight'` -- an earlier still has not finished. `'home_in_flight'` -- another home holds the scope. `'home_not_stoppable'` -- a home drives on a motor controller that cannot stop one. `'scope_disconnected'` -- the scope's lanes are closed, so it takes no command until the application restarts. `'monitor_ended'` -- the motion monitor has ended, so nothing would judge the move. `'position_unread'` -- the move's drive needs a position the motor controller did not report: the relative base, or Z for the backlash approach. `'axis_absent'` -- the scope does not have the motion part asked for. `'not_on_this_scope'` -- the scope does not have another part asked for, such as an LED channel or fan control. `'activity_ended'` -- the command was made under an activity that has ended. `'not_the_activity'` -- a command only the activity holding the scope makes was made by a caller outside it. `'other_led_lit'` -- a capture held at a channel would be lit by another LED, which `RecordingRefusedError` explains as the same fact. `'channel_not_shown'` -- a still was asked of a channel other than the shown one; `ScopeSession.show_channel` shows it.
- `member`: The member or task that was refused, for the log.

`holder`, `holder_trigger` and `missing` are published.

**Fields**

- <a id="HardwareCommandRefusedError.holder"></a>`holder`: `Holder | None` -- The kind of activity holding the scope, when known.
- <a id="HardwareCommandRefusedError.holder_trigger"></a>`holder_trigger`: `Caller | None` -- The holding run's starter, for a run (`'gui'`, `'rest'`, `'api'`); None otherwise.
- <a id="HardwareCommandRefusedError.missing"></a>`missing`: `MissingPart | None` -- The part the command needed and the scope does not have, for `'not_connected'`, `'axis_absent'` and `'not_on_this_scope'`: its `part`, with the axis, channel or address that says which where it is one of several; None otherwise.

| Reason | Cause | REST status |
|---|---|---|
| `activity_ended` | request | 422 |
| `axis_absent` | request | 422 |
| `camera_not_streaming` | state | 409 |
| `capture_in_flight` | state | 409 |
| `channel_not_shown` | state | 409 |
| `exclusive_activity_running` | state | 409 |
| `home_in_flight` | state | 409 |
| `home_not_stoppable` | state | 409 |
| `lid_open_before_motion` | state | 409 |
| `monitor_ended` | restart | 503 |
| `not_connected` | restart | 503 |
| `not_on_this_scope` | request | 422 |
| `not_the_activity` | request | 422 |
| `other_led_lit` | state | 409 |
| `position_unread` | state | 409 |
| `scope_disconnected` | restart | 503 |
| `stage_unpowered_before_motion` | state | 409 |

<a id="HardwareError"></a>
### `lumascope.HardwareError`

A subject: never raised itself; bases `Exception`.

A fault in the hardware (motor, LED, camera).

`except HardwareError` catches every one; the child raised says which
fault it was, with its own reason and title.

<a id="HoldEndedError"></a>
### `lumascope.HoldEndedError`

A notice; bases `Notice`, `Exception`.

A simulated hold on an axis ended before its move reached it: nothing failed.

Raised by the operation `SimulationAPI.hold_axis` returns, which is
otherwise done once the held move has halted at the hold. A notice, as
a stopped move is: the hold's caller acted on a move that was already
over, and a REST caller is answered 409.

**Attributes**

- `axis`: The axis the hold was on.
- `reason`: `'stopped'` -- a STOP ended the move, or came before it. `'superseded'` -- a new target on the axis ended the held move. `'homed'` -- a home of the axis ended it. `'released'` -- the hold was cleared (`clear`) before the move reached it.

Reasons `homed`, `released`, `stopped`, `superseded`: cause state, REST 409.

<a id="HomingFailedError"></a>
### `lumascope.HomingFailedError`

A subject: never raised itself; bases `Exception`.

A home ended without establishing a reference position.

`except HomingFailedError` catches every way a home ends short; the
child raised says which, and its kind with it: `HomingFaultError`
when the home failed, `HomingStoppedError` when a Stop ended it.

**Attributes**

- `home`: What was homed: `'ALL'`, `'Z'` or `'T'`.
- `reason`: The child's code for how the home ended.
- `axes`: The axes left without a known position.

<a id="HomingFaultError"></a>
### `lumascope.HomingFaultError`

A fault; bases `Fault`, `HomingFailedError`.

A home failed: the driver raised, or a homed axis's position could not be read.

Each leaves the axes UNKNOWN, so no caller may take the scope as
knowing where it is. The motors may have moved. Chained from the
driver's exception when there is one.

Its reasons are a failed move's words for the same facts, so a caller
branching on one reads it the same from a home and from a move.

**Attributes**

- `reason`: `'driver_failed'` -- the home raised; `'board_lost'` -- the home raised and the motor board is no longer connected; `'position_unread_after_move'` -- homed, but `axes` could not be read; `'lid_open'` -- the lid was opened while the home was moving. The stage's power is read before a home, never during one, so a home without it is refused, never failed.

Reasons `board_lost`, `driver_failed`, `lid_open`, `position_unread_after_move`: no cause, REST 500.

<a id="HomingStoppedError"></a>
### `lumascope.HomingStoppedError`

A notice; bases `Notice`, `HomingFailedError`.

A home was ended by a Stop: nothing failed.

A notice: the person whose home someone else stopped is told so, as
information, and a REST caller is answered 409. A Stop that landed
before the driver was asked to home names no axis: nothing it homes
had moved.

**Attributes**

- `reason`: `'stopped'` -- a Stop ended the home.
- `axes`: The axes left without a known position; empty for a home a Stop ended before it was driven.

Reason `stopped`: cause state, REST 409.

<a id="HyperstackNotBuiltError"></a>
### `lumascope.HyperstackNotBuiltError`

A fault; bases `Fault`, `CaptureError`.

The hyperstack builder did not build a recording's frames into one file.

Raised by the manual recording's finish when the builder answers
status=False, raises `InputFramesUnusableError` because a frame
cannot be read or cannot share the stack, or cannot write the stack's
file: the frames are on disk as recorded.
The builder's own sentence rides in `message` so the notification the
user sees says why, in the builder's words, rather than telling them to
read a log.

Its reasons are its own, not the input refusal's it may follow: that one
refuses a build asked of frames it cannot use, this one is the recording
failing to get its stack.

**Attributes**

- `message`: The builder's one-paragraph reason, user-facing.
- `reason`: `'builder_declined'` -- the builder answered status=False; `'unreadable_input_frame'` -- a frame could not be read; `'input_frames_not_one_size'` -- the frames are not all one size; `'mixed_input_pixel_types'` -- frames of different pixel types cannot share one stack; `'hyperstack_not_written'` -- the disk refused the stack's file.

Reasons `builder_declined`, `hyperstack_not_written`, `input_frames_not_one_size`, `mixed_input_pixel_types`, `unreadable_input_frame`: no cause, REST 500.

<a id="HyperstacksSavedNotice"></a>
### `lumascope.HyperstacksSavedNotice`

A notice; bases `Notice`, `Exception`.

A run's hyperstacks were built: how many and where, or what was degraded.

Reason `hyperstacks_saved`: no cause, reported, never an answer.

<a id="HyperstacksSavingNotice"></a>
### `lumascope.HyperstacksSavingNotice`

A notice; bases `Notice`, `Exception`.

A run's hyperstacks are being built, which can take minutes.

Reason `hyperstacks_saving`: no cause, reported, never an answer.

<a id="ImageSaveError"></a>
### `lumascope.ImageSaveError`

A fault; bases `Fault`, `CaptureError`.

An image could not be written to disk.

Raised from the `OSError` of an image's write -- a missing or
read-only folder, a full disk, a denied permission -- so the words point
at the disk. A failure before the write (encoding, metadata)
is not this and propagates as itself.

**Attributes**

- `file_loc`: The path the image was to be written to.

Reason `image_save_failed`: no cause, REST 500.

<a id="InputFramesUnusableError"></a>
### `lumascope.InputFramesUnusableError`

A refusal; bases `Refusal`, `CaptureError`, `ValueError`.

Frames handed to an image operation cannot be used, naming each frame.

Raised by the image reader for a frame that is missing or will not
decode, by the canvas check for frames of different sizes, and by the
hyperstack builder for frames whose pixel types cannot share one stack.
A post-processing build answers it as the one group's failure and goes
on with the others, so a damaged frame costs its group, not the run's
other outputs. A `ValueError`, so a caller that skips a frame it
cannot read keeps doing so.

**Attributes**

- `reason`: `'unreadable'` -- a frame is missing or will not decode; `'geometry'` -- the frames are not all one size; `'mixed_pixel_types'` -- the frames' pixel types cannot share one output.
- `detail`: What is wrong with the one frame, without naming it ("Permission denied"), for a build that names its frames itself; None when the message alone says it.

Reasons `geometry`, `mixed_pixel_types`, `unreadable`: cause request, REST 422.

<a id="InstallationFileError"></a>
### `lumascope.InstallationFileError`

A fault; bases `Fault`, `Exception`.

A file the installation ships is missing, unreadable, or not the shape its reader needs.

The installation is at fault, not the user's settings, so this is
deliberately not a `ConfigError`: a host that answers a `ConfigError`
by falling back to the shipped settings template would replace good
settings and still fail on the same file. The reader raises it and logs
nothing; whoever catches it logs it once.

The words advise the step that fixes the file where it is. An installed
build keeps its data in Documents, where the installer writes nothing
and each launch puts back a shipped file that is missing, so a file
there is mended, or removed for the launch to put the shipped copy
back; mending comes first, since the file can hold the user's own
edits. Any other file, the build's own or a run that is not installed,
is reinstalled or restored.

**Attributes**

- `file_path`: The file that could not be used.

Reason `installation_file_unusable`: no cause, REST 500.

<a id="KeepAwakeNotHeldNotice"></a>
### `lumascope.KeepAwakeNotHeldNotice`

A notice; bases `Notice`, `Exception`.

This computer may go to sleep while LumaViewPro is open.

A session is open -- whatever it is doing, a run, a recording, or nothing
between runs -- and the operating system's request to stay awake could
not be taken, or a hold it granted ended. LumaViewPro goes on: a
computer that might sleep is told, never turned into a session that
cannot start. Told at most once per session and reason.

**Attributes**

- `reason`: `'keep_awake_unsupported'` -- this host has no way to take the request (a platform LVP has no backend for, a Linux without `systemd-inhibit`); `'keep_awake_refused'` -- the operating system declined it, or a hold it had granted ended by itself.
- `detail`: The operating system's own words.

Reasons `keep_awake_refused`, `keep_awake_unsupported`: no cause, reported, never an answer.

<a id="LaneCallStillRunningError"></a>
### `lumascope.LaneCallStillRunningError`

A fault; bases `Fault`, `Exception`.

The caller is no longer waiting for a call that has not finished.

The call may still finish: nothing says it failed, nor that it will not
change the scope after this. A fault, never a `TimeoutError`, which
means only that the caller's own wait ran out.

**Attributes**

- `reason`: `'call_overran'` -- the API's own bound on the call ran out: the hardware has stopped answering or is slower than the bound allows. `'lane_closed'` -- the lane carrying the call closed while the call ran: the scope disconnected, or LumaViewPro closed.
- `member`: The API member whose call is still running.
- `timeout_s`: The bound that ran out, for `'call_overran'`; None otherwise.

Reasons `call_overran`, `lane_closed`: no cause, REST 500.

<a id="LedBoardUnavailableError"></a>
### `lumascope.LedBoardUnavailableError`

A fault; bases `Fault`, `BringUpError`.

The LED board did not come up on a scope whose other parts did.

Said once at bring-up rather than once per failed illumination command:
without it the first symptom is a sample under a dark objective and
controls that appear to do nothing. The advice follows the cause.

**Attributes**

- `reason`: The hardware registry's cause, `'not_detected'` and `'port_in_use'` as `CameraNotAvailableError` explains them, or: `'not_responding'` -- the board's port opened and the board answered nothing. `'connect_failed'` -- the board's driver raised while connecting. `'no_driver'` -- no real LED board driver is registered on this installation. Or, not the registry's: `'led_driver_unavailable'` -- no LED board was found, and an LED driver this scope could be using did not load on this installation.

Reasons `connect_failed`, `led_driver_unavailable`, `no_driver`, `not_detected`, `not_responding`, `port_in_use`: no cause, REST 500.

<a id="LedFirmwareWedgedError"></a>
### `lumascope.LedFirmwareWedgedError`

A fault; bases `Fault`, `HardwareError`.

The LED controller's firmware is stuck and did not recover on a soft reset.

Only a power cycle brings it back, and its words say so.

Reason `led_firmware_wedged`: no cause, REST 500.

<a id="LedSafetyOffNotTakenError"></a>
### `lumascope.LedSafetyOffNotTakenError`

A fault; bases `Fault`, `BringUpError`.

The LED board connected but did not confirm the LEDs-off sent on connect.

Sample safety: firmware before the confirmation existed can leave channels
on, photobleaching whatever is on the stage.

**Attributes**

- `reason`: `'safety_off_failed'`.

Reason `safety_off_failed`: no cause, REST 500.

<a id="LiveFolderFileNotWrittenError"></a>
### `lumascope.LiveFolderFileNotWrittenError`

A fault; bases `Fault`, `Exception`.

A file put into the live folder could not be written.

Raised by `ScopeSession.put_live_folder_file`, chained from the
`OSError` of the write, so the words name the file and the operating
system's own reason -- a read-only or full disk, a denied permission.
Nothing is left at the name.

**Attributes**

- `name`: The name under the live folder the file was to be written at.

Reason `live_folder_file_not_written`: no cause, REST 500.

<a id="LiveFolderPathRefusedError"></a>
### `lumascope.LiveFolderPathRefusedError`

A refusal; bases `Refusal`, `ValueError`.

A path the caller gave was refused: it cannot be used as the member uses it.

Raised by `ScopeSession.live_folder_path` for a wire caller's name,
which may reach only the live folder: a name that is a path of its own,
or that climbs out, reaches the rest of the machine. Raised by the
`path_utils` checks for any caller's path that is missing or of the
wrong kind, before the member reads or writes it.

**Attributes**

- `reason`: `'outside_live_folder'` -- the name is empty, absolute, carries a drive or a network share, or leads outside the live folder through `..` or a link. `'capture_location_unusable'` -- the live folder itself is missing or not a folder. `'path_not_found'` -- nothing is at the path. `'not_a_file'` -- a folder is where a file is expected. `'not_a_folder'` -- a file is where a folder is expected. `'wrong_extension'` -- a file to write is named without its kind's extension (a protocol's `.tsv`); the name given is the name written, so nothing adds it. `'file_exists'` -- a file to create is already there; an upload never replaces a file.
- `name`: The name or path that was given.

| Reason | Cause | REST status |
|---|---|---|
| `capture_location_unusable` | state | 409 |
| `file_exists` | request | 422 |
| `not_a_file` | request | 422 |
| `not_a_folder` | request | 422 |
| `outside_live_folder` | request | 422 |
| `path_not_found` | request | 422 |
| `wrong_extension` | request | 422 |

<a id="LoggingConfigurationRefusedError"></a>
### `lumascope.LoggingConfigurationRefusedError`

A refusal; bases `Refusal`, `Exception`.

LumaViewPro's logging was not configured as asked: it is already configured another way.

Raised by `configure_logging` when the process's logging is already
configured otherwise: a decline after the log files opened, the files
after a decline, or either in a process a LumaViewPro program owns. A
process's logging is configured once and never changed, so nothing was
changed: files already open stay open and keep being written, and a
process that declined them opens none. Asking for what the process
already has is no refusal.

**Attributes**

- `reason`: `'logging_configured_otherwise'`.
- `has`: How this process's logging is configured: `'declined'`, `'lumascope'` or `'root'`.
- `asked`: What the refused call asked for, in the same words.

Reason `logging_configured_otherwise`: cause restart, REST 503.

<a id="LowSystemResourcesNotice"></a>
### `lumascope.LowSystemResourcesNotice`

A notice; bases `Notice`, `Exception`.

This PC may slow LumaViewPro: what was past its line when its startup motion ended.

Told once a session, by the session's startup reading
(`ScopeSession.host_reading`), when available memory, free space on
the drive LumaViewPro saves to, or another program's share of the CPU
is past its line, or when LumaViewPro draws on the integrated GPU of a
PC Windows types as hybrid, beside its discrete one. A PC like that looks to the
person like a LumaViewPro defect: slow, freezing, a camera that seems
to drop, a live view slower than the camera. The message opens with
what is past; the memory and disk figures lead only when one of them is.

**Attributes**

- `reading`: The whole reading (`HostReading`).
- `ram_low`: Available memory is under its line.
- `disk_low`: Free space on the save drive is under its line; False when the save folder could not be read.
- `busy`: Each other program over the CPU line (`ProgramCpu`), largest share first.
- `preferred_gpu`: The discrete GPU of a hybrid PC, the one Windows' Graphics setting names High performance, when LumaViewPro is drawing on its integrated one (`GpuAdapter`); None otherwise.

Reason `low_system_resources`: no cause, reported, never an answer.

<a id="MotionInterlockError"></a>
### `lumascope.MotionInterlockError`

A fault; bases `Fault`, `HardwareError`.

The board refused a motion command because a hardware interlock is open.

Raised by a driver whose board guards motion with its own inputs (a
lid switch, the stage's power), read on the wire with the command they
guard. The API turns it into its refusal or its failed home, so it
carries what the API needs to say which one happened: whether any part
of the refused command had already moved, and whether the driver tried
to stop the motors in refusing it.

**Attributes**

- `reason`: `'stage_unpowered'` -- the stage has no power. Or `'lid_open'`, the stage's lid is open, or was opened while the command moved, as `HomingFaultError` explains it for a home.
- `moved`: Whether anything of the refused command had moved.
- `stopped`: Whether the driver sent every motor a stop in refusing it, settled or not; False when no stop was sent, as for a stage without power. The API counts a sent stop as a Stop.

Reasons `lid_open`, `stage_unpowered`: no cause, REST 500.

<a id="MotionNotCompletedError"></a>
### `lumascope.MotionNotCompletedError`

A fault; bases `Fault`, `HardwareError`.

A driven motion did not reach its end.

An axis that did not home, arrive or settle in the time it is given, or
a home that ended before its phases did. Whether a Stop ended it is the
API's stop generation to say, never this type.

Reason `motion_not_completed`: no cause, REST 500.

<a id="MotorBoardUnavailableError"></a>
### `lumascope.MotorBoardUnavailableError`

A fault; bases `Fault`, `BringUpError`.

The motor controller did not come up on a scope whose model has one.

Said once at bring-up, with the advice its cause needs: without it the
first symptom is a stage that does not move and a home refused.

**Attributes**

- `reason`: The hardware registry's cause, one of the five `DriverFallback.cause` names, as `LedBoardUnavailableError` explains them.

Reasons `connect_failed`, `no_driver`, `not_detected`, `not_responding`, `port_in_use`: no cause, REST 500.

<a id="MotorStopFailedError"></a>
### `lumascope.MotorStopFailedError`

A fault; bases `Fault`, `Exception`.

The motor STOP command failed, so the stage may still be moving.

Raised by `stop_motion` when the board did not take the STOP, chained
from the driver's error. A failure, not a refusal: the STOP was sent
and nothing vouches that it landed. The stop generation has already
moved, so no waited move reads itself as arrived.

Reason `motor_stop_failed`: no cause, REST 500.

<a id="MoveFaultError"></a>
### `lumascope.MoveFaultError`

A fault; bases `Fault`, `MoveNotCompletedError`.

A move failed: the motor may have traveled any part of the way.

**Attributes**

- `reason`: `'driver_failed'` -- the motor board did not take the command (chained from the driver's error). `'stalled'` -- the motion monitor gave the axis up: its position stopped changing short of its target, and the stage was halted. `'monitor_ended_mid_move'` -- the motion monitor ended while the axis moved, so nothing could judge the move. `'board_lost'` -- the motor board was lost while the axis moved: found by the drive's own command or by the motion monitor. `'faulted'` -- something else set the axis UNKNOWN during the move, carrying no fault of its own, with no stop before it. `'position_unread_after_move'` -- the board did not report where the axis is: within the stall window after it reported the axis arrived, or when a home read every axis's position. `'status_unread'` -- the board did not report whether the axis arrived, within the stall window. Each leaves the axis UNKNOWN.

Reasons `board_lost`, `driver_failed`, `faulted`, `monitor_ended_mid_move`, `position_unread_after_move`, `stalled`, `status_unread`: no cause, REST 500.

<a id="MoveNotCompletedError"></a>
### `lumascope.MoveNotCompletedError`

A subject: never raised itself; bases `Exception`.

A move ended without its axis arriving at the target.

A waited move that returns means the axis arrived; this move could not
say that, so it raises instead of reporting a position nobody reached.
`except MoveNotCompletedError` catches every way a move ends short;
the child raised says which, and its kind with it: `MoveFaultError`
when the move failed, `MoveStoppedError` when a stop or a later
command ended it.

**Attributes**

- `axis`: The axis whose move did not complete.
- `reason`: The child's code for how the move ended.

<a id="MoveStoppedError"></a>
### `lumascope.MoveStoppedError`

A notice; bases `Notice`, `MoveNotCompletedError`.

A move was ended before it arrived by a stop or a later command: nothing failed.

A notice: the person whose move someone else stopped is told so, as
information, and a REST caller is answered 409. The axis is where the
stop or the later command left it, which its position reports; after
the scope is closed its position is unknown.

**Attributes**

- `reason`: `'stopped'` -- a stop sent while it moved ended it: `stop_motion`, or the close's, even one the board did not take (that failure is reported once, as itself); a turret is then in no known slot. `'lid_open_mid_move'` -- the lid was opened while it moved, and the stage stopped every axis: no one's Stop, and a run that meets it ends naming the lid. `'superseded'` -- another move or a home took the axis before this one arrived; that command's own outcome says where the axis went.

Reasons `lid_open_mid_move`, `stopped`, `superseded`: cause state, REST 409.

<a id="MoveWaitExpiredError"></a>
### `lumascope.MoveWaitExpiredError`

A quiet outcome; bases `MoveNotCompletedError`, `Quiet`, `TimeoutError`.

The caller's own wait ran out with the axis still moving: nothing failed.

A `TimeoutError`, as a caller's own wait expiring always is, and quiet:
the move goes on, and the axis keeps the state its own move gives it.
`TimeoutError` is the last base, so its `OSError` constructor never
reads the axis and reason as an errno.

**Attributes**

- `reason`: `'still_moving'`.

Reason `still_moving`: cause state, REST 409.

<a id="NoHardwareDetectedNotice"></a>
### `lumascope.NoHardwareDetectedNotice`

A notice; bases `Notice`, `Exception`.

Nothing came up at bring-up: no LED board, no motor board, no camera.

One notice for the whole scope, in place of one per part: the person
with no instrument attached needs to be told once, not three times.

**Attributes**

- `reason`: `'no_hardware'` -- nothing was found on USB. `'no_hardware_driver_unavailable'` -- nothing was found, and a driver this scope could be using did not load on this installation.

Reasons `no_hardware`, `no_hardware_driver_unavailable`: no cause, reported, never an answer.

<a id="NoWireFormError"></a>
### `lumascope.NoWireFormError`

A fault; bases `Fault`, `TypeError`.

A value whose type has no wire form was to be sent over the wire.

Reason `no_wire_form`: no cause, REST 500.

<a id="Notice"></a>
### `lumascope.Notice`

The notice kind; bases `LumascopeError`.

An outcome that tells the person something: nothing failed and nothing was declined.

Mixed into an exception whose message is written for the person -- a
capture saved without its position, a long operation starting, a move
someone else stopped. Most are reported, never raised: nothing waits on
them, so the reporter is the whole of their flight. One that ends a
caller's request is raised, as a stopped move is, and reported where
its flight stops. It is shown as a notice under `title` in its own
words, and logged at NOTICE. Its kind belongs to its type, as a
refusal's does, so every client that hears it reads the same answer.

A notice that is raised maps its reason to whether the same request
could succeed later, as a refusal's does; one that is only reported maps
it to None.

<a id="ObjectiveUnknownError"></a>
### `lumascope.ObjectiveUnknownError`

A refusal; bases `Refusal`, `ConfigError`.  
Returned by: [`RuntimeState.frame_point_plate`](#RuntimeState.frame_point_plate).  
Held in: [`OpticsStatus.field_of_view`](#OpticsStatus.field_of_view), [`OpticsStatus.objective`](#OpticsStatus.objective).

No one can say which objective is in the light path.

On a turreted scope the active objective is the objective assigned to
the slot in the light path, so it is unknown when the slot is unknown
(the turret has not been homed or moved since it was last lost), when
the slot has no assignment, or when its assignment names nothing in
the objective catalog. Raised instead of answering with a stored
objective, because an objective that is not in the light path puts a
wrong scale into every image it names.

On a scope with no turret it is unknown until a person has confirmed
the selected objective: the shipped template's, or one put in place of
a stored one the catalog does not hold, is not known to be mounted.

**Attributes**

- `reason`: `'slot_unknown'` -- the turret is in no known slot: it has not been homed or moved since its slot was last lost, or a turret command is still under way. The sentence names the two remedies that work in both: wait for the turret, or home the scope. A turret home or move is not one of them, since the motion gate refuses both while any axis has no known position. `'slot_unassigned'` -- the slot in the light path has no objective assigned. `'not_in_catalog'` -- the slot in the light path is assigned an objective that is not in the objective catalog. `'none_selected'` -- no objective has been confirmed, as on a scope with no turret before a person says which objective is installed; `ScopeSession.confirm_objective` answers it.
- `slot`: The slot in the light path, or None when that is what is unknown.

Reasons `none_selected`, `not_in_catalog`, `slot_unassigned`, `slot_unknown`: cause state, REST 409.

<a id="OperationSettleRefusedError"></a>
### `lumascope.OperationSettleRefusedError`

A refusal; bases `Refusal`, `RuntimeError`.

Code holding an operation tried to settle it: to set its result or its exception.

Only the work behind an operation settles it, so every holder reads the
outcome the work had. A `RuntimeError`, as a Future's own refusal of
a second settle is.

**Attributes**

- `reason`: `'settled_by_its_producer'`.
- `member`: The member that was called.

Reason `settled_by_its_producer`: cause request, REST 422.

<a id="OperationWaitExpiredError"></a>
### `lumascope.OperationWaitExpiredError`

A quiet outcome; bases `Quiet`, `TimeoutError`.

A wait on an operation ran out of its `timeout` with the operation still going: nothing failed.

Raised by `Operation.result` and `Operation.exception`. A
`TimeoutError`, as a caller's own wait expiring always is, and quiet:
the operation goes on, to be waited on again or stopped. An operation
that ended in a `TimeoutError` of its own raises that one instead.
`TimeoutError` is the last base, so its `OSError` constructor never
reads the words as an errno.

**Attributes**

- `reason`: `'still_running'`.
- `operation`: The `Operation` waited on, still running when this was raised.
- `timeout_s`: The wait that ran out, in seconds.

Reason `still_running`: cause state, REST 409.

<a id="PackagesNotAsPinnedError"></a>
### `lumascope.PackagesNotAsPinnedError`

A fault; bases `Fault`, `Exception`.

A source run's installed packages are not the ones `requirements.txt` pins.

Raised at the API package's import, before anything third-party loads,
on every host: the GUI shows it in its startup window, and the REST
server and any other program show its words as the uncaught
exception's message.
No `except` can name it, since the import that would bind the name
is the one that raises. The words name each package and the fix, each
half for the launch it fixes: the install script with the run script
it writes, to start LumaViewPro; the pip line naming the Python that
ran and the file by absolute path, to run another program with that
Python, shown only when it can install into itself. The install script
can choose another Python than the one that ran, so the halves are
never alternatives for one launch. Each path and command stands on a
line of its own. The fix is carried as data too, for a display that
acts on it.

**Attributes**

- `reason`: `'packages_not_as_pinned'` -- a package that applies to this host is missing or at another version than its pin. `'pins_unread'` -- `requirements.txt` cannot be read, or a line in it is not a requirement, so nothing can be judged.
- `rows`: The packages not as pinned; empty for `pins_unread`.
- `python`: The Python that ran.
- `install_script`: The install script's absolute path, or None for `pins_unread`, whose fix is the source got again.
- `install_args`: The arguments the install script is started with.
- `pip_line`: The pip command that installs the pins into the Python that ran, or None when it cannot install into itself or nothing can be judged.

Reasons `packages_not_as_pinned`, `pins_unread`: no cause, REST 500.

<a id="PixelSizeUnknownError"></a>
### `lumascope.PixelSizeUnknownError`

A refusal; bases `Refusal`, `Exception`.  
Returned by: [`RuntimeState.frame_point_plate`](#RuntimeState.frame_point_plate).  
Held in: [`OpticsStatus.field_of_view`](#OpticsStatus.field_of_view).

The objective is known and a camera is connected, but no distance on the sample can be measured.

A distance on the sample is a number of the camera's pixels times the
size of one: the objective's focal length, the scope's tube lens and
sensor pixel (its declared optics) and the camera's binning, over the
frame the camera delivers. Raised instead of moving or measuring by a
guessed scale. An unknown objective is `ObjectiveUnknownError` and
no camera the camera's `'not_connected'`; this is what is left.

**Attributes**

- `reason`: `'optics_undeclared'` -- the scope does not declare its tube lens or its sensor's pixel size, so no scale can be derived on it. `'binning_unread'` -- the camera has not reported its binning. `'frame_size_unread'` -- the camera has not reported the size of its frames.

| Reason | Cause | REST status |
|---|---|---|
| `binning_unread` | state | 409 |
| `frame_size_unread` | state | 409 |
| `optics_undeclared` | request | 422 |

<a id="PluginError"></a>
### `lumascope.PluginError`

A subject: never raised itself; bases `Exception`.

A plugin failed: it did not load, or it failed after loading.

Nothing raises these: the plugin host catches the plugin's own failure
and has no caller to raise to, so each is built to be reported, chained
from the plugin's exception when there is one so the log record carries
that traceback. A plugin is separately versioned and may not be ours,
so its failure is a fault for the person to hear about while the rest
of the application carries on.

Each kind's title is its class's; the words name the plugin.

<a id="PluginFailedError"></a>
### `lumascope.PluginFailedError`

A fault; bases `Fault`, `PluginError`.

A loaded plugin failed while the host was calling it.

**Attributes**

- `plugin_name`: The plugin that failed.
- `hook`: What the host was calling the plugin for.
- `detail`: The plugin's own account of the failure, when it gave one.

Reason `plugin_failed`: no cause, REST 500.

<a id="PluginNotLoadedError"></a>
### `lumascope.PluginNotLoadedError`

A fault; bases `Fault`, `PluginError`.

Plugins found at discovery did not load, every one of them in one outcome.

Discovery reports once, when it ends: the reporter merges notices that
share a title within its window, so one outcome per plugin would show
only the first of several failing together. The host chains every
plugin's own exception, as an `ExceptionGroup`, so the one log record
carries each traceback.

**Attributes**

- `failures`: What did not load, each with its name and why, in the order discovery found them.

Reason `plugin_not_loaded`: no cause, REST 500.

<a id="PluginProcessorSkippedError"></a>
### `lumascope.PluginProcessorSkippedError`

A fault; bases `Fault`, `PluginError`.

A run's post-processing by a plugin did not run: the plugin was unloaded first.

The session's close unloads plugins before it waits for the work under
way, because unloading a plugin is what stops its own work; a
run that finishes during that wait -- or after a host unloaded the
plugins itself -- then hands its folder to processors no longer loaded. The folder and its images are complete; only the
plugin's processing of it is missing, so the person is told which run
to process again.

**Attributes**

- `run`: The run whose folder was not processed, by its protocol name or its folder.
- `folder`: The run's folder.
- `plugin_name`: The plugin whose processing did not run.

Reason `processor_skipped`: no cause, REST 500.

<a id="PluginRegistrationError"></a>
### `lumascope.PluginRegistrationError`

A refusal; bases `Refusal`, `Exception`.

A plugin asked a namespace for something this LumaViewPro does not give.

The plugin is NOT loaded and the app continues. The loader catches the
raise from the plugin's register(ctx) and reports it as that plugin's
load failure. The same registration fails again unchanged, so its cause
is the request.

**Attributes**

- `reason`: `'name_taken'` -- the namespace already holds a plugin of that name; `'rest_namespace_reserved'` -- a plugin cannot add REST routes in this release.

Reasons `name_taken`, `rest_namespace_reserved`: cause request, REST 422.

<a id="PositionOutOfRangeError"></a>
### `lumascope.PositionOutOfRangeError`

A refusal; bases `Refusal`, `ValueError`.

An absolute move was commanded beyond the axis's travel.

The driver's own response to an out-of-travel target is to clamp it
to the nearest limit and drive there, which reports success at a
position nobody asked for: a protocol step saved beyond this scope's
travel images the wrong place, and nothing in the log distinguishes
that from a step that went where it was told. Refusing by name makes
the substitution impossible rather than silent.

Subclasses ValueError because an out-of-travel target is the same
kind of bad argument as a non-numeric one, and callers already
written to catch ValueError from this call keep working.

The message reaches the user verbatim, so it names the axis, the
request, and the range that refused it, each a whole number as one and
any other to two decimals: a plate position converted from a click is
a float of sixteen digits, and the range it is refused against is
rounded to two. The attributes keep the exact values.

`bound` names WHICH limit refused, because two of them can: the
axis's own travel, and the coarse safety ceiling that rejects a
nonsense magnitude before any axis is consulted. Telling someone
their entry is "outside the travel range 0.0 to 80000.0" when it was
really refused as absurd points them at the wrong number. `quantity`
likewise distinguishes a position from a relative distance. One
optional argument each rather than a second exception class: the
refusal is the same event, and only the sentence differs.

**Attributes**

- `position`: What was asked for.
- `bound`: Which limit refused it.
- `quantity`: What was refused: a position, a distance, a plate position.

`axis` and `limits` are published, so a client corrects the move
without reading the words.

**Fields**

- <a id="PositionOutOfRangeError.axis"></a>`axis`: `Axis` -- The axis whose position or distance was refused.
- <a id="PositionOutOfRangeError.limits"></a>`limits`: `tuple[float, float]` -- The lowest and highest value `bound` allows, in the quantity's own unit.

Reason `position_out_of_range`: cause request, REST 422.

<a id="PostProcessingFailedError"></a>
### `lumascope.PostProcessingFailedError`

A fault; bases `Fault`, `CaptureError`.

A post-processing build did not produce everything it was asked for.

Raised whether nothing or only part was produced: a group that failed,
a group refused because its output would share a name with another's,
or frames a video could not add. What WAS produced rides along, so a
caller that keeps artifacts keeps them, and no caller can read an
incomplete build as a complete one.

**Attributes**

- `operation`: The operation's name as a person reads it ("Stitch").
- `produced_paths`: Every artifact that was written.
- `output_root`: The folder the artifacts went under, or None.
- `errors`: Every item that failed and why, in order, as (item, cause) pairs; the message states each cause once.
- `reason`: `'post_processing_failed'` -- the build produced nothing. `'post_processing_incomplete'` -- the build produced part of what it was asked for, named in `produced_paths`.

**Fields**

- <a id="PostProcessingFailedError.excluded_inputs"></a>`excluded_inputs`: `tuple[ExcludedInput, ...]` -- The files of each kind the build did not take, as a complete build's result names them; empty for an operation that reads no protocol folder (Quick Enhance, a cell count).

Reasons `post_processing_failed`, `post_processing_incomplete`: no cause, REST 500.

<a id="PostProcessingRefusedError"></a>
### `lumascope.PostProcessingRefusedError`

A refusal; bases `Refusal`, `CaptureError`.

What a post-processing operation was given cannot yield the output asked of it.

Nothing broke: the folder holds no images, no groups this operation can
combine, only derived outputs, only groups whose outputs would share a
name, source images in a format the operation cannot re-read, protocol
data that could not be loaded, a recording's details file that cannot be
read, or outputs the folder's protocol would
name outside the folder; or the cell-count method it was
given cannot be used. The message says which, in words written for the
person, and what to do. Or the scope's state refused it: a build
started while something holds the scope or a run's files are still
being written would share the process's cores, interpreter lock and
disk with that work (`'exclusive_activity_running'`,
`'files_writing'`), and the same request may succeed once it ends, or
once the stalled file writer is recovered (`'files_writing_stalled'`,
with that recovery as its `remedy`); or the drive it would write on
has less free than a run needs to start (`'disk_space_insufficient'`).

**Attributes**

- `operation`: The operation's name as a person reads it ("Stitch").
- `reason`: Machine-readable refusal code. `'axis_not_plottable'` -- a graph's X or Y names a column of the results file that axis cannot take. `'collision'` -- every image group would write an output under a name another group's output shares, so nothing could be built. `'excluded_inputs'` -- the folder holds only derived outputs, which the build does not take as input. `'fit_impossible'` -- the graphed values cannot give the trendline asked for. `'graph_incomplete'` -- a graph was asked for without a results file, an X axis and a Y axis. `'invalid_path'` -- no folder was given to process. `'invalid_setting'` -- a setting of the build is not one it can use, such as no build chosen, an image shape or scale that is not one, or a playback rate below 1 frame per second. `'manifest_unreadable'` -- a recording's details file is there but cannot be opened, is not JSON, or holds a fact that is not its kind, so the video would build without the color and rate it records. `'method_invalid'` -- the cell-count method holds something the count cannot use. `'method_unreadable'` -- the cell-count method file cannot be read, is not JSON, or has no metadata naming its type and version. `'no_data'` -- the folder holds images, but not the data this operation needs: no Z-stack for a z-projection, no recording frames for a video, nothing a count could count, or a recording where stills are needed. `'no_images'` -- the folder holds no image files. `'no_scale'` -- the image states no scale, so it is counted in pixels, and the method filters a size in um; the method's `pixels_per_um` gives it one. `'output_outside_folder'` -- the folder's protocol names a step whose output would be written outside the folder. `'protocol_data_unreadable'` -- the folder's protocol data could not be loaded. `'results_unreadable'` -- the cell-count results file cannot be read as one LumaViewPro writes. `'unsupported_source_format'` -- the source images are not TIFF or OME-TIFF, which the build re-reads. `'exclusive_activity_running'`, `'files_writing'`, `'files_writing_stalled'` and `'disk_space_insufficient'` (the drive the build writes on has less free than a run needs to start), as `ProtocolRunRefusedError` explains them, `'capture_location_unusable'` (the free space where the build would write cannot be read), as `CaptureLocationError` explains it, `'unreadable'`, as `InputFramesUnusableError` explains it, and `'names_exhausted'`, as `CaptureLocationError` explains it (a cell count's results and every numbered name after them), are the same facts.
- `remedy`: The file writer's recovery, for `'files_writing_stalled'`; else None.

`holder` and `holder_trigger` are published, so a REST problem
carries who holds the scope beside the words, as a run's start does.

**Fields**

- <a id="PostProcessingRefusedError.holder"></a>`holder`: `Holder | None` -- The kind of activity holding the scope, for `'exclusive_activity_running'`; else None.
- <a id="PostProcessingRefusedError.holder_trigger"></a>`holder_trigger`: `Caller | None` -- Who started the run behind the refusal -- `'gui'`, `'rest'` or `'api'`: the run that holds the scope, or the finished run whose files are still being written; None when no run is behind it.

| Reason | Cause | REST status |
|---|---|---|
| `axis_not_plottable` | request | 422 |
| `capture_location_unusable` | state | 409 |
| `collision` | request | 422 |
| `disk_space_insufficient` | state | 409 |
| `excluded_inputs` | request | 422 |
| `exclusive_activity_running` | state | 409 |
| `files_writing` | state | 409 |
| `files_writing_stalled` | state | 409 |
| `fit_impossible` | request | 422 |
| `graph_incomplete` | request | 422 |
| `invalid_path` | request | 422 |
| `invalid_setting` | request | 422 |
| `manifest_unreadable` | request | 422 |
| `method_invalid` | request | 422 |
| `method_unreadable` | request | 422 |
| `names_exhausted` | state | 409 |
| `no_data` | request | 422 |
| `no_images` | request | 422 |
| `no_scale` | request | 422 |
| `output_outside_folder` | request | 422 |
| `protocol_data_unreadable` | request | 422 |
| `results_unreadable` | request | 422 |
| `unreadable` | request | 422 |
| `unsupported_source_format` | request | 422 |

<a id="ProtocolAsksForStimulationError"></a>
### `lumascope.ProtocolAsksForStimulationError`

A refusal; bases `ProtocolFormatError`.

A protocol file that asks for stimulation, which this release does not perform.

A file written before the protocol's stimulation was removed can ask for
it, and under the release that wrote it a run stimulated. Loaded, it
would run every step and stimulate none, saying nothing, so it is
refused: the words name the first step or Layer Settings channel that
asks, as the file spells it, and how to put the file right.

**Attributes**

- `reason`: `'stimulation_not_performed'`.

Reason `stimulation_not_performed`: cause request, REST 422.

<a id="ProtocolError"></a>
### `lumascope.ProtocolError`

A subject: never raised itself; bases `Exception`.

A protocol's file, steps or run.

Its children's words are written for the person unless a child says
otherwise.

<a id="ProtocolFormatError"></a>
### `lumascope.ProtocolFormatError`

A refusal; bases `Refusal`, `ProtocolError`.

A protocol LumaViewPro cannot take: a file it cannot parse, or steps that do not validate.

A refusal: the file or the configuration is the person's, nothing broke,
and the answer is to fix or choose another. The words say what is wrong
and, for a file, name it, so the one report -- a warning in these words,
one log line -- needs no log line of its own beside each check.

**Attributes**

- `reason`: `'protocol_invalid'`.
- `file`: The file refused, or None for a protocol built in memory.

Reason `protocol_invalid`: cause request, REST 422.

<a id="ProtocolNotLoadedError"></a>
### `lumascope.ProtocolNotLoadedError`

A fault; bases `Fault`, `ProtocolError`.

A protocol file could not be read.

Raised by `ScopeSession.load_protocol`, chained from the `OSError` of the
read, so the words name the file and the operating system's own reason
-- a missing file, a denied permission, a drive that went away. A file
that was read but is not a protocol LumaViewPro can take is
`ProtocolFormatError` instead.

**Attributes**

- `file`: The path that could not be read.

Reason `protocol_not_loaded`: no cause, REST 500.

<a id="ProtocolNotSavedError"></a>
### `lumascope.ProtocolNotSavedError`

A fault; bases `Fault`, `ProtocolError`.

A protocol could not be written to its file.

Raised by `ScopeSession.save_protocol`, chained from the `OSError` of the write,
so the words name the file and the operating system's own reason -- a
missing or read-only folder, a full disk, a file another program holds --
rather than guessing one. The write goes to a file beside the target
first, so a file already there is unchanged.

**Attributes**

- `file`: The path the protocol was to be written to.

Reason `protocol_not_saved`: no cause, REST 500.

<a id="ProtocolRunRefusedError"></a>
### `lumascope.ProtocolRunRefusedError`

A refusal; bases `Refusal`, `ProtocolError`.  
Held in: [`Status.run_refused`](#Status.run_refused).

A sequenced run, or the protocol it would run, was refused before any state was committed.

Raised by SequencedCaptureRunner.prepare() when a run cannot start
(already running, files still writing, empty protocol, validation
errors, hardware not connected), by the protocols API when a protocol
or a step names something this scope cannot do, and by the protocol
builder for a z-stack asked for with no range. Each of those raises it
without reporting it: the boundary the caller sits behind reports it
once, so a REST caller is answered and a GUI user is shown it.

Its message is the sentence a person reads, so a headless caller that
prints it prints what the GUI shows.

**Attributes**

- `reason`: Machine-readable refusal code for callers that map refusals to responses (REST status codes, UI branches). `'already_running'` -- a run already holds the scope; its `Operation.stop()` ends it (over REST, `DELETE /api/v1/jobs/{id}`), or wait for it. `'exclusive_activity_running'` -- another exclusive activity, such as a diagnostic, a home or a run, holds the scope, and the work asked for is not made under it. `'recording_active'` -- a video recording is in progress, or a previous one is still finishing. `'files_writing'` -- the last run is still writing its files; wait on its `Operation.files`. `'files_writing_stalled'` -- the last run's file writer has stopped making progress, and has to be recovered before a new run starts. `'post_processing_running'` -- a build is on the post-processing lane, and a capture never overlaps one. `'autofocus_running'` -- an autofocus sweep from a run that has ended did not stop, and still occupies the autofocus thread. `'not_connected'` -- a part the work needs is not connected, and none reconnects during a session (its cable, then a restart); the boards are `unconnected_parts`. `'camera_not_streaming'` -- the camera is connected and delivers no frames; `ImagingAPI.enable_streaming` starts it. `'camera_not_delivering'` -- the run has a video step and no `video.max_fps`, and no delivered rate of the camera's was measured within the run start's wait, so the disk the step will write cannot be sized; `ImagingAPI.enable_streaming`, or a `video.max_fps`, answers it. `'frame_size_unknown'` -- the run saves images and the camera's frame size or depth is not known, so what it will write cannot be sized. `'disk_space_insufficient'` -- free space at the save location is below what starting needs: what the whole run will write, and never less than the floor every start shares, which the message states. `'capture_location_unusable'` -- the run's save location cannot hold the run folder, or its free space cannot be read. `'position_unknown'` -- an axis this scope has does not know its position, so the scope has to be homed first, before a run starts or a step is added or updated; the axes are `axes_without_position`. `'lid_open_before_motion'` -- the stage's lid is open, so the stage refuses to move. `'stage_unpowered_before_motion'` -- the stage has no power. `'no_acquiring_channel'` -- no channel, or not the step's, is set to acquire, so there is no step to make. `'channel_already_in_add'` -- another step added with this one already takes the channel, and steps added together are one composite with one image per channel. `'composite_two_transmitted_channels'` -- a composite run has more than one transmitted channel set to capture. `'composite_video_channel'` -- a composite run has a channel set to capture video; a composite merges still images. `'turret_slot_ambiguous'` -- a step recorded no turret slot, and its objective is assigned to two or more; answered by `point_steps_at_turret_slot`. `'turret_slot_reassigned'` -- the turret slot a step recorded now holds another objective; answered by `point_steps_at_turret_slot`. `'turret_objectives_unassigned'` -- the protocol uses an objective no turret slot is assigned. `'objective_not_mounted'` -- on a scope with no turret, the protocol names an objective other than the selected one. `'sequence_name_invalid'` -- the run's name is a path: it holds a separator or a drive, or is `..`. `'empty_protocol'` -- the protocol has no steps. `'validation_failed'` -- the protocol's steps fail the pre-run validation; the message names the errors. `'composite_needs_two_channels'` -- a composite run has fewer than two channels set to capture. `'tiling_unknown'` -- the tile grid asked for is not one this installation offers. `'tiling_scale_unknown'` -- the scope cannot report its pixel size, so a tile grid's spacing is unknown. `'zstack_not_configured'` -- a z-stack's range or step size is not greater than zero. `'already_tiled'` -- every step of the protocol is tiled already, so a grid has no step to tile. `'objective_not_in_catalog'` -- a step being tiled names an objective the scope's catalog does not hold, so its tile spacing is unknown. `'tiles_outside_travel'` -- tiles of the grid fall outside the stage's travel. `'zslices_outside_travel'` -- z-slices of the stack fall outside Z's travel. `'positions_outside_travel'` -- steps of the protocol, a step being added, or a scan's return position fall outside the stage's travel. `'camera_range_unread'` -- the camera's gain and exposure range could not be read after its last readout change, so no step's value can be held to it; it is read again at the next binning, frame size or pixel format change. `'positions_unreachable'` -- the work needs motion on an axis this scope has no motor for. `'step_position_missing'` -- steps have no position on an axis this scope moves, having been recorded on a scope without it, or a step being added was given none there. `'not_on_this_scope'` -- steps take a channel this scope does not have, as `HardwareCommandRefusedError` explains it (`missing`: the first such channel's part; the words name every one, and the steps). `'channel_unknown'` -- steps name a channel no release has, a typo or a hand edit. `'objectives_require_turret'` -- the protocol changes objective between steps, and this scope has no turret to change it. `'objective_not_given'` -- a protocol with a channel set to acquire was built from a configuration that names no objective. `'focus_not_given'` -- a channel has no saved focus, and the configuration names no current Z to image it at. `'overlap_out_of_range'` -- the tile overlap is outside 0 to 50 percent. `'values_out_of_range'` -- channel settings the protocol would store hold values no channel setting takes; the message names each.
- `message`: The sentence; the same text as the exception's message.
- `remedy`: The action that answers this refusal, or None. A stalled file writer has one (recover it); a writer still making progress does not, since its files will land.

`holder`, `holder_trigger`, `unconnected_parts`,
`axes_without_position` and `missing` are published, so a REST
problem carries who holds the scope, which boards are missing, which
axes have no position and which part the scope lacks, beside the words.

**Fields**

- <a id="ProtocolRunRefusedError.axes_without_position"></a>`axes_without_position`: `dict[Axis, AxisState]` -- Each axis that does not know its position, mapped to its `AxisState`, in the scope's axis order, as `MotionAPI.axes_without_position` answers it, for `'position_unknown'`, which always names at least one; empty for every other reason.
- <a id="ProtocolRunRefusedError.holder"></a>`holder`: `Holder | None` -- The kind of activity holding the scope (`AUTOFOCUS` for a sweep in flight), or None when the refusal is not holder-shaped (validation, hardware, file drain).
- <a id="ProtocolRunRefusedError.holder_trigger"></a>`holder_trigger`: `Caller | None` -- Who started the run that holds the scope -- `'gui'`, `'rest'` or `'api'`; for a file-drain refusal the just-finished run's, for an autofocus sweep the run that dispatched it. None when no run is behind the holder -- a recording's kind IS the holder.
- <a id="ProtocolRunRefusedError.missing"></a>`missing`: `MissingPart | None` -- The part the protocol needs and the scope does not have, for `'not_on_this_scope'`, as a hardware command names it; None for every other reason.
- <a id="ProtocolRunRefusedError.unconnected_parts"></a>`unconnected_parts`: `tuple[Board, ...]` -- The boards not connected, each a `Board`, for `'not_connected'`, which always names at least one; empty for every other reason.

| Reason | Cause | REST status |
|---|---|---|
| `already_running` | state | 409 |
| `already_tiled` | request | 422 |
| `autofocus_running` | state | 409 |
| `camera_not_delivering` | state | 409 |
| `camera_not_streaming` | state | 409 |
| `camera_range_unread` | state | 409 |
| `capture_location_unusable` | state | 409 |
| `channel_already_in_add` | request | 422 |
| `channel_unknown` | request | 422 |
| `composite_needs_two_channels` | request | 422 |
| `composite_two_transmitted_channels` | request | 422 |
| `composite_video_channel` | request | 422 |
| `disk_space_insufficient` | state | 409 |
| `empty_protocol` | request | 422 |
| `exclusive_activity_running` | state | 409 |
| `files_writing` | state | 409 |
| `files_writing_stalled` | state | 409 |
| `focus_not_given` | request | 422 |
| `frame_size_unknown` | state | 409 |
| `lid_open_before_motion` | state | 409 |
| `no_acquiring_channel` | state | 409 |
| `not_connected` | restart | 503 |
| `not_on_this_scope` | request | 422 |
| `objective_not_given` | request | 422 |
| `objective_not_in_catalog` | request | 422 |
| `objective_not_mounted` | state | 409 |
| `objectives_require_turret` | request | 422 |
| `overlap_out_of_range` | request | 422 |
| `position_unknown` | state | 409 |
| `positions_outside_travel` | request | 422 |
| `positions_unreachable` | request | 422 |
| `post_processing_running` | state | 409 |
| `recording_active` | state | 409 |
| `sequence_name_invalid` | request | 422 |
| `stage_unpowered_before_motion` | state | 409 |
| `step_position_missing` | request | 422 |
| `tiles_outside_travel` | request | 422 |
| `tiling_scale_unknown` | request | 422 |
| `tiling_unknown` | request | 422 |
| `turret_objectives_unassigned` | state | 409 |
| `turret_slot_ambiguous` | state | 409 |
| `turret_slot_reassigned` | state | 409 |
| `validation_failed` | request | 422 |
| `values_out_of_range` | request | 422 |
| `zslices_outside_travel` | request | 422 |
| `zstack_not_configured` | request | 422 |

<a id="ProtocolScheduleRefusedError"></a>
### `lumascope.ProtocolScheduleRefusedError`

A refusal; bases `ProtocolFormatError`.

A period or duration the scope cannot run, refused rather than changed.

**Attributes**

- `reason`: `'schedule_not_runnable'`.
- `key`: `'period'` or `'duration'`.
- `value`: What was given, as given.

Reason `schedule_not_runnable`: cause request, REST 422.

<a id="ProtocolStepsInvalidNotice"></a>
### `lumascope.ProtocolStepsInvalidNotice`

A notice; bases `Notice`, `Exception`.

A protocol holds a step the run will refuse, after a load or an edit.

The load and the edit still succeed, so the step can be fixed in the
app; the run is refused at start until every step is valid. The words
are the validator's own lines, one per field.

Reason `protocol_steps_invalid`: no cause, reported, never an answer.

<a id="Quiet"></a>
### `lumascope.Quiet`

The quiet outcome kind; bases `LumascopeError`.

An outcome that is recorded and never shown: nothing failed and nothing was declined.

Mixed into an exception that tells a caller something it may need to act
on -- a script learning its handle is stale -- but that the person at the
instrument has no reason to see. It is logged at INFO in its own words and
never becomes a notification. Whether an outcome is quiet belongs to its
type, never to the code that raises or catches it, so every client reads
the same answer. A message on a quiet exception is written for the log.

Every reason maps to its `RefusalCause`, as a refusal's does, since a
quiet outcome answers a caller's request too.

<a id="RecordIncompleteError"></a>
### `lumascope.RecordIncompleteError`

A fault; bases `Fault`, `CaptureError`.

Captures a run made are missing from its execution record.

Post-processing reads the record to find a run's images, so an image
with no row is skipped by stitching and video builds.

**Attributes**

- `missing`: Captures with no row.
- `attempted`: Captures the run attempted.
- `lost`: Each row the record knows it lost, as (step name, why): a row whose own write failed. A shortfall with none lost is the captures that never reached a row, such as images not written.

Reason `record_incomplete`: no cause, REST 500.

<a id="RecordingDetailsNotSavedError"></a>
### `lumascope.RecordingDetailsNotSavedError`

A fault; bases `Fault`, `CaptureError`.

A recording's details file could not be written; its frames are whole.

Raised from the write's error, which its words state. The details file
is the only record of the recording's channel color and measured rate,
so a video built from these frames later falls back to grayscale and a
default rate.

One recording's (a manual recording, a protocol video step) says so of
itself; a protocol run's end says it once for every video step that lost
its file, naming the first.

Reason `recording_details_not_saved`: no cause, REST 500.

<a id="RecordingFinalizeError"></a>
### `lumascope.RecordingFinalizeError`

A fault; bases `Fault`, `CaptureError`.

A recording finished but its output could not be fully assembled.

Raised around what failed in the finish of a manual recording or of a
protocol video step, and chained from it. Its words say what was saved
is kept only for a recording saved as frames, each a finished file; an
MP4 is finished at its close alone.

**Attributes**

- `protocol_step`: True for a protocol video step, False for a manual recording; each is named in its own words.

Reason `recording_finalize_failed`: no cause, REST 500.

<a id="RecordingFramesUnstampedError"></a>
### `lumascope.RecordingFramesUnstampedError`

A fault; bases `Fault`, `CaptureError`.

A recording's frames all came from the camera without their timestamps.

In a recording whose times are the camera's frame starts, a frame
without its tick has no time on that clock and is not kept, so a
recording sent only such frames saved none. The camera was delivering:
this is not a stalled camera and not an empty feed.

**Attributes**

- `frames_unstamped`: Frames the camera sent without their timestamps.
- `protocol_step`: True for a protocol video step, False for a manual recording.

Reason `frames_unstamped`: no cause, REST 500.

<a id="RecordingPositionNotRecordedNotice"></a>
### `lumascope.RecordingPositionNotRecordedNotice`

A notice; bases `Notice`, `Exception`.

A frames recording started that cannot yet record where its frames are.

An unknown axis is recorded from the moment it becomes known; with no
labware or stage offset there is no plate frame to record X and Y in.

**Attributes**

- `unknown_axes`: The axes whose position is unknown at the start.
- `has_plate`: Whether a plate frame exists to record X and Y in.

Reason `position_not_recorded`: no cause, reported, never an answer.

<a id="RecordingRefusedError"></a>
### `lumascope.RecordingRefusedError`

A refusal; bases `Refusal`, `CaptureError`.

A video recording start was refused before any state was committed.

Raised when a recording cannot begin: a run or another recording
already holds the scope, or the recorder is still draining the last
one. The recording controllers raise it too for the refusals they
own: a previous recording still finishing, an inactive camera,
insufficient disk. Mirrors the
ProtocolRunRefusedError shape so callers reconcile state the same way
in both directions. Nothing reports it as it is raised: the caller that
asked for the recording reports it where its flight ends.

**Attributes**

- `reason`: Machine-readable refusal code for callers that map refusals to responses (REST status codes, UI branches). A reason it shares with another refusal is explained there: with `ProtocolRunRefusedError`, and `'capture_location_unusable'` and `'names_exhausted'` with `CaptureLocationError`. Its own: `'falsifying_change_in_flight'` -- an objective, camera frame or LED-lighting change is under way, which a recording would capture through. `'other_led_lit'` -- an LED other than the shown channel's is lit, and the recording is named for the shown channel. `'camera_holds_another_channel'` -- the camera holds another channel's settings than the shown channel's, which the recording is named for. `'changes_not_in_force'` -- a change the scope recorded (a setting, the light, a move) did not come into force within a capture's limit, so the first frame would have been made before it.
- `message`: One-sentence user-facing refusal body; the same text as the exception's message.

`holder` and `holder_trigger` are published.

**Fields**

- <a id="RecordingRefusedError.holder"></a>`holder`: `Holder | None` -- The kind of activity holding the scope, or None when the refusal is not about a holder.
- <a id="RecordingRefusedError.holder_trigger"></a>`holder_trigger`: `Caller | None` -- Who started the holding run (`'gui'`, `'rest'`, `'api'`) when the holder is 'protocol'; None for a recording holder.

Reasons `camera_holds_another_channel`, `capture_location_unusable`, `changes_not_in_force`, `disk_space_insufficient`, `exclusive_activity_running`, `falsifying_change_in_flight`, `names_exhausted`, `other_led_lit`, `post_processing_running`, `recording_active`: cause state, REST 409.

<a id="RecordingSavedLateNotice"></a>
### `lumascope.RecordingSavedLateNotice`

A notice; bases `Notice`, `Exception`.

A recording kept every frame, and saving them finished long after it ended.

Told once saving has finished, never during a recording: the notice is a
pop-up, which would take the person's next tap, Stop included. The
raiser passes the facts; the words are the type's.

Reason `recording_saved_late`: no cause, reported, never an answer.

<a id="RecordingStoppedError"></a>
### `lumascope.RecordingStoppedError`

A fault; bases `Fault`, `CaptureError`.

A manual recording was stopped before anyone asked it to stop.

Built by the recording's own watch when the camera stops delivering
frames, the free disk falls below what it needs or the save location
refuses its frames, and reported where it is detected: no caller is
waiting on a recording that is running. Its words say what was saved is
kept only for a recording saved as frames, each a finished file; an
MP4's close is still to run, and tells itself if it fails
(`VideoNotFinishedError`).

**Attributes**

- `reason`: `'camera_disconnected'` -- the camera is no longer active. `'camera_stalled'` -- the camera stopped delivering frames for longer than the recording's exposure allows. `'disk_space_critical'`, as `RunFailedError` explains it: a recording stops as a run ends. `'write_failed'`, as `RunFailedError` explains it: two frames in a row could not be saved, and the words say why in the system's.

Reasons `camera_disconnected`, `camera_stalled`, `disk_space_critical`, `write_failed`: no cause, REST 500.

<a id="Refusal"></a>
### `lumascope.Refusal`

The refusal kind; bases `LumascopeError`.

A request the scope declined: nothing broke, and the person who asked can act on it.

Mixed into an exception whose message is written for that person. It is
shown as a warning under `title`, in its own words, and logged as one
line with no traceback: a refusal is a designed outcome, not a crash.

Every reason a refusal carries maps to its `RefusalCause`, listed
under its class in Outcomes: whether the same request could succeed
later with the caller changing nothing.

A refusal with a remedy (the root's `remedy`) is shown as an offer to
take it.

<a id="RestServerNotStartedError"></a>
### `lumascope.RestServerNotStartedError`

A fault; bases `Fault`, `Exception`.

The REST server was not started: a `rest_api` setting cannot be used, or its port could not be taken.

Raised by `build_server`, through which every host serves,
before anything is served. A setting that cannot be used is named with
why; a port that could not be taken is chained from the `OSError` of
the bind, so the words name the address and the operating system's own
reason -- another program on the port, or an address that is not this
computer's (an unplugged cable withdraws its address). The GUI runs on
without a server; the headless server exits.

**Attributes**

- `brief`: Why, in a few words: the operating system's reason, or the settings that cannot be used.

Reason `rest_server_not_started`: no cause, REST 500.

<a id="RunCheckFailedError"></a>
### `lumascope.RunCheckFailedError`

A fault; bases `Fault`, `ProtocolError`.

A run could not be checked before it started: a check itself crashed.

Raised by SequencedCaptureRunner.prepare() when validating the protocol
raised instead of answering. Not a refusal: nothing was declined -- the
question could not be asked, and the crash that stopped it is chained as
`__cause__` so its traceback is logged with this. Nothing is committed
and nothing needs unwinding, as for a refusal. Not reported where it is
raised: the caller that asked for the run reports it where its flight
ends. A hardware read the check makes is not wrapped: what the camera or
the stage raises reaches the caller as itself, in that part's own words.

**Attributes**

- `reason`: Machine-readable cause. `'validation_crashed'` -- the protocol's pre-run validation raised before it produced an answer.
- `message`: The sentence a user reads; the same text as the exception's message.

Reason `validation_crashed`: no cause, REST 500.

<a id="RunCleanupFailedError"></a>
### `lumascope.RunCleanupFailedError`

A fault; bases `Fault`, `CaptureError`.

Steps that put the scope back after a run did not finish.

The run's own ending stands; what failed is the restore after it, so
the LEDs, the camera's gain and exposure or the stage may not be where
the person expects. The run's outcome names the steps too.

**Attributes**

- `steps`: Each failed step's name, in the order they failed.

Reason `cleanup_failed`: no cause, REST 500.

<a id="RunEndedByStopNotice"></a>
### `lumascope.RunEndedByStopNotice`

A notice; bases `Notice`, `Exception`.

STOP was pressed while a run was live, or a STOP cut a move of the run, so the run ended.

The run's outcome carries it as status `'aborted'`, reason
`'stage_stopped'`, in these words, and the person is told once when the
run ends: the run's owner may not be the one who pressed STOP (a REST
client, the GUI's button). A STOP the run never heard ends it the same
way once it cuts a move the run made: a client's stop of an earlier move
of its own, which halts every axis, or a press whose tell found no run
yet. The words say the stage was told to stop, which is true whether or
not the board took the STOP, and whichever host sent it; a STOP it did
not take is reported as that failure, where it was sent.

Reason `stage_stopped`: no cause, reported, never an answer.

<a id="RunFailedError"></a>
### `lumascope.RunFailedError`

A fault; bases `Fault`, `CaptureError`.

The instrument ended a run: the fault that ended it, in its own words.

Fatal: the person is told even during an unattended run, since the run
they left is no longer running. The title and words are the run's
ending's, so a client reading the run's outcome and one hearing this
read the same.

**Attributes**

- `reason`: The ending's machine-readable cause, one of `RunEndReason`'s failures a run that took a step ends with, each meaning what the set says: every failure but those only a start meets, with `'camera_disconnected'` in both.

Reasons `autofocus_failed`, `autofocus_not_started`, `camera_disconnected`, `camera_failure`, `captures_failed`, `consecutive_scan_failures`, `disk_space_critical`, `file_writer_stalled`, `hardware_disconnected`, `interlock`, `position_lost`, `run_loop_crashed`, `video_writer_died`, `write_failed`: no cause, REST 500.

<a id="RunFailedToStartError"></a>
### `lumascope.RunFailedToStartError`

A fault; bases `Fault`, `CaptureError`.

A run was committed to and did not start, in its ending's words.

Not fatal: it is reported after the run's cleanup has lifted the
unattended mute, so the person who started it sees it.

**Attributes**

- `reason`: The ending's machine-readable cause, one of the seven failures a run that never took a step ends with, each meaning what `RunEndReason` says; `'camera_disconnected'` ends a running run too, as `RunFailedError`.

Reasons `camera_disconnected`, `camera_lane_stalled`, `camera_read_failed`, `capture_location_failed`, `dispatch_refused`, `run_dir_init_failed`, `start_failed`: no cause, REST 500.

<a id="RunFilesNotWrittenError"></a>
### `lumascope.RunFilesNotWrittenError`

A fault; bases `Fault`, `CaptureError`.

A build that reads a run's images back found them not all written.

Raised by the wait a post-run build makes on its run's writes -- the
composite merge and the hyperstack build -- so neither builds from a
folder that is still filling or that lost images: the artifact would be
silently incomplete. Nothing is built.

**Attributes**

- `reason`: `'write_batch_timeout'` -- the run's writes did not finish within the build's bound. `'write_batch_abandoned'` -- some of the run's writes never ran: the file writer was recovered, or the app shut down, while they were outstanding. `'write_batch_not_taken'` -- some of the run's images never reached the file writer: it was stuck, or had stopped taking work, when they were handed over. `'write_batch_save_failed'` -- saving some of the run's images failed on disk. `'write_batch_disk_full'` -- some of the run's images were refused because the save drive was nearly full. `'write_batch_video_unfinished'` -- a video step's file did not finish. `RunImagesNotSavedError` carries all but the first as the same facts.
- `unfinished_video`: For `'write_batch_video_unfinished'`, the first video that did not finish and why, as (the video, the cause), which the words state.

Reasons `write_batch_abandoned`, `write_batch_disk_full`, `write_batch_not_taken`, `write_batch_save_failed`, `write_batch_timeout`, `write_batch_video_unfinished`: no cause, REST 500.

<a id="RunImagesNotSavedError"></a>
### `lumascope.RunImagesNotSavedError`

A fault; bases `Fault`, `CaptureError`.

Images a run captured are not on disk.

Reported once, when the run's last write lands -- the one moment the
count is known, since a run's images keep landing after it ends.

**Attributes**

- `reason`: Why images are not on disk, as `RunFilesNotWrittenError` explains it.
- `not_written`: Images the run captured that are not on disk.
- `written`: Images that landed.

Reasons `write_batch_abandoned`, `write_batch_disk_full`, `write_batch_not_taken`, `write_batch_save_failed`, `write_batch_video_unfinished`: no cause, REST 500.

<a id="RunIncompleteError"></a>
### `lumascope.RunIncompleteError`

A fault; bases `Fault`, `CaptureError`.

A run reached its end without every capture it was asked for.

The run's outcome carries it as status `'incomplete'`, reason
`'captures_failed'`, in these words; the person is told once when the
run ends. The images that were captured are saved.

**Attributes**

- `asked`: Captures the run was asked for.
- `captured`: Captures that produced an image.
- `failed_steps`: The name of each step whose capture failed, in the order they failed.

Reason `captures_failed`: no cause, REST 500.

<a id="RunWaitExpiredError"></a>
### `lumascope.RunWaitExpiredError`

A quiet outcome; bases `ProtocolError`, `Quiet`, `TimeoutError`.

A run's waiting form ran out of its `timeout_s` with the run still going: nothing failed.

Raised by a `ProtocolRunner` `run_*` member. A `TimeoutError`, as a caller's own
wait expiring always is, and quiet: the run goes on, and `operation`
is the caller's hold on it, to wait on again or to stop. `TimeoutError`
is the last base, so its `OSError` constructor never reads the words
as an errno.

**Attributes**

- `reason`: `'still_running'`.
- `member`: The waiting form that was called.
- `operation`: The run's `Operation`, still running when this was raised.

Reason `still_running`: cause state, REST 409.

<a id="RunWriteRefusedError"></a>
### `lumascope.RunWriteRefusedError`

A refusal; bases `Refusal`, `CaptureError`.

A write was handed to a run whose writes have ended.

A run's writes end when its cleanup closes them, or when a writer
recovery or a shutdown abandons them. A write arriving after that
belongs to no run: taken, it would count toward the next run's files or
land after the finished run said its files were written. The caller
says what was not saved. Nothing broke in declining it, and the same
write into a live run is taken, so its cause is the state.

**Attributes**

- `reason`: `'run_writes_ended'` -- the run's cleanup closed its writes. `'writes_abandoned'` -- a writer recovery or a shutdown abandoned the run's remaining writes. `'writer_shut_down'` -- the file lane itself no longer takes work.

Reasons `run_writes_ended`, `writer_shut_down`, `writes_abandoned`: cause state, REST 409.

<a id="ScopeDisconnectError"></a>
### `lumascope.ScopeDisconnectError`

A fault; bases `Fault`, `Exception`.

One or more parts of the microscope did not shut down cleanly.

Raised by the scope's shutdown (`ScopeSession.shutdown`) only after every teardown step has
run, so one part's failure never leaves the others connected. Names
each step that failed, on its board, in the order the teardown reached
it, and is chained from the first one's error. Each step's error is
kept private and logged where it was caught: an exception has no wire
form, so what a client reads is each failure's reason. A failure, not
a refusal.

**Attributes**

- `reason`: `'disconnect_failed'`.

**Fields**

- <a id="ScopeDisconnectError.failures"></a>`failures`: `tuple[DisconnectFailure, ...]` -- The steps that failed, in teardown order.

Reason `disconnect_failed`: no cause, REST 500.

<a id="ScopeInUseError"></a>
### `lumascope.ScopeInUseError`

A refusal; bases `Refusal`, `Exception`.

A real scope was asked for while another is driving the microscope.

Raised by a real scope's construction, before any of its hardware is
opened, when another process holds the installation's instance lock --
a LumaViewPro, a REST server or a script -- or another real scope in
this process holds it: a process drives one real scope. Nothing was
opened: the whole scope is refused.

**Attributes**

- `reason`: `'scope_in_use'`.

Reason `scope_in_use`: cause state, REST 409.

<a id="ScopeModelDeferredNotice"></a>
### `lumascope.ScopeModelDeferredNotice`

A notice; bases `Notice`, `Exception`.

A scope model saved that is not the one running.

The scope takes its model from the selection, so the selection applies
when it is next brought up and changes nothing yet.

Reason `scope_model_deferred`: no cause, reported, never an answer.

<a id="ServerRefusedError"></a>
### `lumascope.ServerRefusedError`

A refusal; bases `Refusal`, `Exception`.

A request the REST server itself answers: it never reached a member.

Raised by the REST server for a request it answers itself: from its request
reader, its handle and job stores, its idempotency keys, its live view
and its close. What the refusal is lives here; how it is sent -- each
reason's status, the `Retry-After` header for a refusal that waiting
may lift (`'overloaded'`, `'no_frame_yet'`) -- is the server's,
read from this record.

**Attributes**

- `reason`: The machine-readable code. `'not_found'` -- the route, the handle or the job asked for is not there. `'invalid_request'` -- the request's arguments do not fit its member. `'method_not_allowed'` -- the route does not answer the method it was asked with. `'unsupported_media_type'` -- the request's body is not JSON. `'body_too_large'` -- the request's body is larger than its route takes; nothing past the ceiling was held, and nothing ran. `'body_too_slow'` -- the request's body did not arrive within its deadline; nothing ran, and the connection is closed. `'handle_shared'` -- the handle asked to be forgotten is one every client shares, and it is kept. `'overloaded'` -- the server holds as many handles, jobs or uploads as it keeps; asking again later may succeed. `'session_closing'` -- the session is closing, and the server first: it finishes what is under way, answers nothing new, and exits; `SessionClosingError` is the same fact at the session. `'no_frame_yet'` -- the live view has no frame to show, because the camera sent none in time; asking again later may succeed. `'not_cancelable'` -- the job is a call held as a job when it outlived its wait, and holds no operation to stop. `'idempotency_key_reused'` -- the `Idempotency-Key` was sent before with a different request; a key is sent again only to retry the same request. `'client_not_allowed'` -- the scope serves only the clients its `rest_api.allowed_clients` names, and the request came from another address. `'wrong_host'` -- the request's `Host` names another server than the address and port it serves on. `'foreign_origin'` -- a page from another site sent the request.

**Fields**

- <a id="ServerRefusedError.errors"></a>`errors`: `tuple[UnfitArgument, ...] | None` -- For `'invalid_request'` from the request reader, each argument that does not fit; None otherwise.

| Reason | Cause | REST status |
|---|---|---|
| `body_too_large` | request | 413 |
| `body_too_slow` | state | 408 |
| `client_not_allowed` | request | 403 |
| `foreign_origin` | request | 403 |
| `handle_shared` | request | 422 |
| `idempotency_key_reused` | request | 422 |
| `invalid_request` | request | 422 |
| `method_not_allowed` | request | 405 |
| `no_frame_yet` | state | 503 |
| `not_cancelable` | state | 409 |
| `not_found` | request | 404 |
| `overloaded` | state | 503 |
| `session_closing` | restart | 503 |
| `unsupported_media_type` | request | 415 |
| `wrong_host` | request | 421 |

<a id="SessionClosingError"></a>
### `lumascope.SessionClosingError`

A refusal; bases `Refusal`, `Exception`.

Something was asked of the session while it is closing, and was not done.

Raised for a run, a recording, a home or a
diagnostic while `ScopeSession.shutdown` runs: the close finishes the
work already under way, then releases the hardware, so nothing new may
start in between. Once the close has finished, nothing takes the scope
again: a start whose own checks come first is refused by them, finding
the scope disconnected, and any other is refused here when it takes the
scope -- a home, or a run that passed its checks before the close
finished. Work inside an activity already under way -- a run's video
step under its run -- is not refused. Nothing was taken.

Raised too for work on one of the session's own executors (the file
writer, post-processing, the worker pool, diagnostics) that had not
started when the executor closed, and for work put on one after it
closed: that work was not done. And for a setting or file write asked
once the session has closed, which would be read back and never saved.

**Attributes**

- `reason`: `'session_closing'`.
- `activity`: The kind of activity that was refused; None for work an executor did not do.
- `work`: The work an executor did not do, for the log; None for an activity.

Reason `session_closing`: cause restart, REST 503.

<a id="SettingRefusedError"></a>
### `lumascope.SettingRefusedError`

A refusal; bases `Refusal`, `ConfigError`.

A settings write was refused; nothing was written.

Raised by `ScopeSession.update_settings` and `set_live_folder`, by
the members that own a ranged setting (`set_channel_settings`,
`set_image_mode`) and for a settings dict handed to a session, at
`create`'s door. A caller that maps refusals to
responses branches on `reason`; a person reads the message.

**Attributes**

- `reason`: `'has_member'` -- the setting is changed by its own member, named in `member` by its path from the session (the camera's as `scope.camera.<name>`). `'host_only'` -- that member is in-process or not published: only the application hosting the scope changes the setting, and a REST client reads it. `'not_a_setting'` -- no setting has this path. `'block'` -- the path names a block of settings, which is written one setting at a time. `'installation_only'` -- the setting is read only from the installation's settings file. `'not_a_number'` -- the setting holds a number and the value is not a finite one: a string, a `bool`, NaN or an infinity, as an argument is refused for it (`ArgumentRefusedError`). `'wrong_kind'` -- the value is not the other kind the setting holds, or is a number with a fraction where the setting holds a whole number. `'out_of_range'` -- the value is outside the setting's range. `'model_named_by_board'` -- the scope model was chosen on a scope whose board names its own, which it runs as at every start (`ScopeSession.select_model`). `'not_offered'` -- the setting holds a closed set (a `StrEnum`, such as `image_mode`'s `ImageMode`, or the log level's names, taken in any case) and the value is not one of its values.
- `detail`: Why, as a clause about the value (`'it must be above 0, not 0'`), for a caller that names the setting its own way: a protocol step's column.
- `takes`: The range the value is outside, as a clause (`'at least 0'`, `'above 0 and at most 1'`, `'a whole number between 1 and 100'`), for an `'out_of_range'` or `'wrong_kind'` refused by a range's bound or a whole number's, and for the log level's `'not_offered'`, whose names no `StrEnum` lists; otherwise None. In-process: a REST problem carries the message, as its `detail`, not this. A caller judging an argument by a setting's rule says it in the argument's own words.

`path`, `member` and `limits` are published, so a REST problem
names the setting refused, the member and the range, beside the words:
for `'has_member'` the member to call instead, for `'host_only'`
the in-process one only the host calls.

**Fields**

- <a id="SettingRefusedError.limits"></a>`limits`: `tuple[float, float] | None` -- The lowest and highest value the setting takes, for an `'out_of_range'` or `'wrong_kind'` whose rule includes both its ends; otherwise None. A rule with one end, or an end the value must be past (`'above 0 and at most 1'`), has no lowest or highest value to name: its words are the message's alone.
- <a id="SettingRefusedError.member"></a>`member`: `str | None` -- The member that changes the setting, for `'has_member'`, and for `'host_only'` when that member is published (in-process); otherwise None.
- <a id="SettingRefusedError.path"></a>`path`: `str` -- The dotted path that was written.

Reasons `block`, `has_member`, `host_only`, `installation_only`, `model_named_by_board`, `not_a_number`, `not_a_setting`, `not_offered`, `out_of_range`, `wrong_kind`: cause request, REST 422.

<a id="SettingsFileError"></a>
### `lumascope.SettingsFileError`

A fault; bases `Fault`, `ValueError`.

A settings file exists but could not be turned into a settings dict.

Reason `settings_file_unreadable`: no cause, REST 500.

<a id="SettingsFileNotReplacedError"></a>
### `lumascope.SettingsFileNotReplacedError`

A fault; bases `Fault`, `ConfigError`.

The unreadable settings file could not be moved aside after the user chose to start over.

Raised by the retire, chained from the `OSError` the rename raised, so
the words name the file and the operating system's own reason rather
than guessing one: a lock by another program is the common cause on
Windows, but a permissions or disk fault reads the same to a guess. The
settings stay provisional, so nothing is lost and the question can be
answered again.

**Attributes**

- `file`: The settings file that is still in place.

Reason `settings_file_not_replaced`: no cause, REST 500.

<a id="SettingsFileNotWrittenError"></a>
### `lumascope.SettingsFileNotWrittenError`

A fault; bases `Fault`, `ConfigError`.

The session's settings could not be written to its settings file.

Reported by the session's save, chained from the `OSError` of the
write, so the words name the file and the operating system's own reason.
The write goes beside the file first, so the file already there is
unchanged; the next accepted write, and the close, save again.

**Attributes**

- `file`: The settings file that was to be written.

Reason `settings_file_not_written`: no cause, REST 500.

<a id="SettingsNotSavedNotice"></a>
### `lumascope.SettingsNotSavedNotice`

A notice; bases `Notice`, `Exception`.

The session's accepted settings writes are kept in memory, not saved.

Told once per session and reason, at the first save the session
withholds: the write itself was accepted and is in effect, so nothing
was refused, but a person who expects it at the next start must hear
that it will not be there.

**Attributes**

- `reason`: `'settings_provisional'` -- the app is running on the shipped template because the user's file could not be used, and that file is left as it is until they decide. `'settings_unmeasured'` -- no hardware came up this session, so the per-channel values are defaults, not values measured on this scope.
- `file`: The file the writes would have been saved to.

Reasons `settings_provisional`, `settings_unmeasured`: no cause, reported, never an answer.

<a id="SimulatorTierFallbackNotice"></a>
### `lumascope.SimulatorTierFallbackNotice`

A notice; bases `Notice`, `Exception`.

A simulated scope runs the fast tier where its settings chose another.

The firmware and realistic tiers run the boards' firmware in a
MicroPython process, and this computer has no runtime for it. Told once,
at the session's create, and kept on `Status.simulator_tier` for a
client that was not listening; the setting is left as chosen.

**Attributes**

- `declared`: The tier the settings chose.
- `missing`: Why the runtime is not there, as the runtime check says it.

Reason `simulator_tier_fallback`: no cause, reported, never an answer.

<a id="SingleScanNotice"></a>
### `lumascope.SingleScanNotice`

A notice; bases `Notice`, `Exception`.

A timed run will perform one scan, because of its period and duration.

Reason `single_scan`: no cause, reported, never an answer.

<a id="SlowFileWritesNotice"></a>
### `lumascope.SlowFileWritesNotice`

A notice; bases `Notice`, `Exception`.

A run spent long enough waiting on the save disk to say so at its end.

Reason `slow_file_writes`: no cause, reported, never an answer.

<a id="StepEditRefusedError"></a>
### `lumascope.StepEditRefusedError`

A refusal; bases `Refusal`, `ProtocolError`.

A value a step writer cannot take; the protocol is unchanged.

A name with nothing left once cleaned, a value not of its column's type,
an insert that names no place or two, or another channel for a slice of
a z-stack. A refusal, as a missing step is.

Reason `step_value_refused`: cause request, REST 422.

<a id="StepNotFoundError"></a>
### `lumascope.StepNotFoundError`

A refusal; bases `Refusal`, `ProtocolError`.

A step index the protocol does not have, refused before anything is read or written.

A refusal: the caller named a step, and the words say which steps there
are. Unmarked, a Delete on an empty protocol was reported as a fault --
"Operation failed", an ERROR and a traceback for a designed answer.

The words name no index: the index is the API's, zero-based, and a
person who typed a step number into the panel counts from 1. A caller
that wants it reads it here.

**Attributes**

- `reason`: `'no_such_step'`.
- `index`: The index refused, as the caller gave it.
- `num_steps`: How many steps the protocol has.

Reason `no_such_step`: cause request, REST 422.

<a id="StoredSettingReplacedNotice"></a>
### `lumascope.StoredSettingReplacedNotice`

A notice; bases `Notice`, `Exception`.

Saved settings no write could store, replaced by the shipped values at load.

One notice names every value one load replaced: the notification center
shows one notice of a kind at a time, so a notice per value showed the
first and hid the rest. Each value is replaced for its key alone, in the
settings the app runs on and so in the file at its next save.

**Attributes**

- `replacements`: `(path, saved, used)` for each replaced setting: its dotted path, the value the settings file held, and the shipped value now in its place.

Reason `stored_setting_replaced`: no cause, reported, never an answer.

<a id="SupportReportNotSavedError"></a>
### `lumascope.SupportReportNotSavedError`

A fault; bases `Fault`, `Exception`.

A support report or a logs zip was not saved.

A fault, not a refusal: the report ran and something under it failed.
Chained from that failure, whose words the message carries, so the
person can say what went wrong when they write to support without the
report.

**Attributes**

- `report`: Which ZIP was not saved.

Reason `support_report_not_saved`: no cause, REST 500.

<a id="ValueClampedNotice"></a>
### `lumascope.ValueClampedNotice`

A notice; bases `Notice`, `Exception`.

Values written past the attached hardware's limit; each was set at the limit.

Reported once per call by the writer that held the values to the limit,
every value of the call in one notice, so the person, and a client on
the event stream, learn that what runs is not what was asked. The value
set is what the writer answers and what it stores. Never reported for a
value the writer was not handed: a stored value applied at bring-up is
`ChannelSettingCappedNotice`'s.

**Attributes**

- `clamped`: `(where, setting, asked, applied)` for each value: what was written to (`'camera'`, a channel, or a run's step), the setting, the value asked for and the limit it was set at. Every value is here; the words name the first five and count the rest.

`named` maps a setting to the name a caller writes it by, where the
two differ (a channel's `sum` is its `frames_summed`): the words use
that name, and `clamped` keeps the setting.

Reason `value_clamped`: no cause, reported, never an answer.

<a id="VideoFramesDroppedError"></a>
### `lumascope.VideoFramesDroppedError`

A fault; bases `Fault`, `CaptureError`.

Frames the camera sent a recording were not all saved, so its video has gaps.

A frame is lost when its write failed; when it came from the camera
without its timestamp in a recording whose times are the camera's, so
it was never kept; when it was skipped because frames waited to be
saved while the PC's memory ran short; or when the camera numbered it
and it never reached the recording. Every kept frame states its own
time, so each loss shows as a gap. The recording's manifest carries the
counts too.

**Attributes**

- `failed_writes`: Each of them as (the frame, why), in the words a person reads; said once per cause.
- `lost_in`: A manual recording, one protocol video step, or every video step of a protocol run together.

The counts are published, so a REST problem carries them beside the
words.

**Fields**

- <a id="VideoFramesDroppedError.frames_lost_at_camera"></a>`frames_lost_at_camera`: `int | None` -- Frames the camera sent that never reached the recording; None for a camera that numbers no frames, whose losses are not known.
- <a id="VideoFramesDroppedError.frames_selected"></a>`frames_selected`: `int` -- Frames the recording selected.
- <a id="VideoFramesDroppedError.frames_skipped"></a>`frames_skipped`: `int` -- Frames skipped because this PC could not save frames as fast as the camera sent them.
- <a id="VideoFramesDroppedError.frames_unstamped"></a>`frames_unstamped`: `int` -- Frames that came without the camera's timestamp and were left out.
- <a id="VideoFramesDroppedError.write_failures"></a>`write_failures`: `int` -- Selected frames that could not be written.

Reason `video_frames_dropped`: no cause, REST 500.

<a id="VideoNotFinishedError"></a>
### `lumascope.VideoNotFinishedError`

A fault; bases `Fault`, `CaptureError`.

A video file could not be finished, so it may not open.

Raised when the encoder's last flush or the file's close fails at the
end of a recording or a video build (a full disk, a drive lost at the
close), chained from what failed, whose words it states. The file is
released either way; a recording keeps it, since it is the only copy of
what was captured, and a video build removes it, since its source frames
remain.

**Attributes**

- `output_path`: The video file that was not finished.

Reason `video_not_finished`: no cause, REST 500.

<a id="VideoWriterFailedError"></a>
### `lumascope.VideoWriterFailedError`

A fault; bases `Fault`, `CaptureError`.

The recording's video writer stopped working, so the recording ended.

Chained from what escaped the writer. Its words say what was saved is
kept only for a recording saved as frames, each a finished file; an MP4
is finished at its close alone. On a protocol video step the run is
stopped too, and the run's ending carries these same words, so a caller
reading the run's outcome reads what the person was shown.

**Attributes**

- `protocol_step`: True for a protocol video step, False for a manual recording; each is named in its own words.

Reason `video_writer_died`: no cause, REST 500.

## Routes

Each member's route. The server's own (jobs, handles, events, the live view, files, `/still`, `openapi.json`) are in [REST](guide/rest.md).

| Method | Path | Member |
|---|---|---|
| `POST` | `/api/v1/add_step` | [`ScopeSession.add_step`](#ScopeSession.add_step) |
| `GET` | `/api/v1/app_version` | [`ScopeSession.app_version`](#ScopeSession.app_version) |
| `POST` | `/api/v1/apply_focus_to_channel_steps` | [`ScopeSession.apply_focus_to_channel_steps`](#ScopeSession.apply_focus_to_channel_steps) |
| `POST` | `/api/v1/apply_remedy` | [`ScopeSession.apply_remedy`](#ScopeSession.apply_remedy) |
| `POST` | `/api/v1/apply_tiling` | [`ScopeSession.apply_tiling`](#ScopeSession.apply_tiling) |
| `POST` | `/api/v1/apply_zstacking` | [`ScopeSession.apply_zstacking`](#ScopeSession.apply_zstacking) |
| `GET` | `/api/v1/bookmark` | [`ScopeSession.bookmark`](#ScopeSession.bookmark) |
| `GET` | `/api/v1/bring_up_record` | [`ScopeSession.bring_up_record`](#ScopeSession.bring_up_record) |
| `GET` | `/api/v1/channel_auto_gain_lock` | [`ScopeSession.channel_auto_gain_lock`](#ScopeSession.channel_auto_gain_lock) |
| `GET` | `/api/v1/channel_colors` | [`ScopeSession.channel_colors`](#ScopeSession.channel_colors) |
| `GET` | `/api/v1/channel_settings` | [`ScopeSession.channel_settings`](#ScopeSession.channel_settings) |
| `PUT` | `/api/v1/channel_settings` | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) |
| `POST` | `/api/v1/clear_turret_objective` | [`ScopeSession.clear_turret_objective`](#ScopeSession.clear_turret_objective) |
| `POST` | `/api/v1/confirm_objective` | [`ScopeSession.confirm_objective`](#ScopeSession.confirm_objective) |
| `GET` | `/api/v1/control` | [`ScopeSession.control`](#ScopeSession.control) |
| `POST` | `/api/v1/create_empty_protocol` | [`ScopeSession.create_empty_protocol`](#ScopeSession.create_empty_protocol) |
| `GET` | `/api/v1/current_slot_objective_question` | [`ScopeSession.current_slot_objective_question`](#ScopeSession.current_slot_objective_question) |
| `POST` | `/api/v1/delete_step` | [`ScopeSession.delete_step`](#ScopeSession.delete_step) |
| `POST` | `/api/v1/discard_pending_video` | [`ScopeSession.discard_pending_video`](#ScopeSession.discard_pending_video) |
| `POST` | `/api/v1/end_control` | [`ScopeSession.end_control`](#ScopeSession.end_control) |
| `GET` | `/api/v1/engineering_mode` | [`ScopeSession.engineering_mode`](#ScopeSession.engineering_mode) |
| `PUT` | `/api/v1/engineering_mode` | [`ScopeSession.set_engineering_mode`](#ScopeSession.set_engineering_mode) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/capture_root` | [`Protocol.capture_root`](#Protocol.capture_root) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/channel_settings` | [`Protocol.channel_settings`](#Protocol.channel_settings) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/duration_s` | [`Protocol.duration_s`](#Protocol.duration_s) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/file_path` | [`Protocol.file_path`](#Protocol.file_path) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/has_unsaved_changes` | [`Protocol.has_unsaved_changes`](#Protocol.has_unsaved_changes) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/labware_id` | [`Protocol.labware_id`](#Protocol.labware_id) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/num_scans` | [`Protocol.num_scans`](#Protocol.num_scans) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/num_steps` | [`Protocol.num_steps`](#Protocol.num_steps) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/period_s` | [`Protocol.period_s`](#Protocol.period_s) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/step_records` | [`Protocol.step_records`](#Protocol.step_records) |
| `GET` | `/api/v1/handles/Protocol/{handle_id}/tiling` | [`Protocol.tiling`](#Protocol.tiling) |
| `POST` | `/api/v1/handles/ProtocolRunner/{handle_id}/start_autofocus` | [`ProtocolRunner.start_autofocus`](#ProtocolRunner.start_autofocus) |
| `POST` | `/api/v1/handles/ProtocolRunner/{handle_id}/start_autofocus_all_steps` | [`ProtocolRunner.start_autofocus_all_steps`](#ProtocolRunner.start_autofocus_all_steps) |
| `POST` | `/api/v1/handles/ProtocolRunner/{handle_id}/start_composite` | [`ProtocolRunner.start_composite`](#ProtocolRunner.start_composite) |
| `POST` | `/api/v1/handles/ProtocolRunner/{handle_id}/start_protocol` | [`ProtocolRunner.start_protocol`](#ProtocolRunner.start_protocol) |
| `POST` | `/api/v1/handles/ProtocolRunner/{handle_id}/start_single_scan` | [`ProtocolRunner.start_single_scan`](#ProtocolRunner.start_single_scan) |
| `POST` | `/api/v1/handles/ProtocolRunner/{handle_id}/start_zstack` | [`ProtocolRunner.start_zstack`](#ProtocolRunner.start_zstack) |
| `GET` | `/api/v1/held_by_other` | [`ScopeSession.held_by_other`](#ScopeSession.held_by_other) |
| `GET` | `/api/v1/host_reading` | [`ScopeSession.host_reading`](#ScopeSession.host_reading) |
| `GET` | `/api/v1/labware_id` | [`ScopeSession.labware_id`](#ScopeSession.labware_id) |
| `PUT` | `/api/v1/labware_id` | [`ScopeSession.select_labware`](#ScopeSession.select_labware) |
| `POST` | `/api/v1/last_run` | [`ScopeSession.last_run`](#ScopeSession.last_run) |
| `GET` | `/api/v1/last_save_folder` | [`ScopeSession.last_save_folder`](#ScopeSession.last_save_folder) |
| `POST` | `/api/v1/light_shown_channel` | [`ScopeSession.light_shown_channel`](#ScopeSession.light_shown_channel) |
| `GET` | `/api/v1/live_folder_listing` | [`ScopeSession.live_folder_listing`](#ScopeSession.live_folder_listing) |
| `POST` | `/api/v1/load_protocol` | [`ScopeSession.load_protocol`](#ScopeSession.load_protocol) |
| `POST` | `/api/v1/manual_capture/start_save_still` | [`ManualCaptureController.start_save_still`](#ManualCaptureController.start_save_still) |
| `GET` | `/api/v1/manual_recording/elapsed_s` | [`ManualRecordingController.elapsed_s`](#ManualRecordingController.elapsed_s) |
| `GET` | `/api/v1/manual_recording/is_draining` | [`ManualRecordingController.is_draining`](#ManualRecordingController.is_draining) |
| `GET` | `/api/v1/manual_recording/is_recording` | [`ManualRecordingController.is_recording`](#ManualRecordingController.is_recording) |
| `GET` | `/api/v1/manual_recording/pending_writes` | [`ManualRecordingController.pending_writes`](#ManualRecordingController.pending_writes) |
| `GET` | `/api/v1/manual_recording/recording_dir` | [`ManualRecordingController.recording_dir`](#ManualRecordingController.recording_dir) |
| `POST` | `/api/v1/manual_recording/start` | [`ManualRecordingController.start`](#ManualRecordingController.start) |
| `POST` | `/api/v1/manual_recording/stop` | [`ManualRecordingController.stop`](#ManualRecordingController.stop) |
| `GET` | `/api/v1/model_at_next_start` | [`ScopeSession.model_at_next_start`](#ScopeSession.model_at_next_start) |
| `POST` | `/api/v1/new_protocol` | [`ScopeSession.new_protocol`](#ScopeSession.new_protocol) |
| `GET` | `/api/v1/objective_id` | [`ScopeSession.objective_id`](#ScopeSession.objective_id) |
| `GET` | `/api/v1/objective_question` | [`ScopeSession.objective_question`](#ScopeSession.objective_question) |
| `GET` | `/api/v1/plate_position` | [`ScopeSession.plate_position`](#ScopeSession.plate_position) |
| `GET` | `/api/v1/plugin_api_level` | [`ScopeSession.plugin_api_level`](#ScopeSession.plugin_api_level) |
| `GET` | `/api/v1/plugin_health` | [`ScopeSession.plugin_health`](#ScopeSession.plugin_health) |
| `POST` | `/api/v1/point_steps_at_turret_slot` | [`ScopeSession.point_steps_at_turret_slot`](#ScopeSession.point_steps_at_turret_slot) |
| `POST` | `/api/v1/post_processing/cell_count_size_scale` | [`PostProcessingAPI.cell_count_size_scale`](#PostProcessingAPI.cell_count_size_scale) |
| `GET` | `/api/v1/post_processing/default_cell_count_method` | [`PostProcessingAPI.default_cell_count_method`](#PostProcessingAPI.default_cell_count_method) |
| `POST` | `/api/v1/post_processing/graph` | [`PostProcessingAPI.graph`](#PostProcessingAPI.graph) |
| `GET` | `/api/v1/post_processing/graph_options` | [`PostProcessingAPI.graph_options`](#PostProcessingAPI.graph_options) |
| `GET` | `/api/v1/post_processing/load_cell_count_method` | [`PostProcessingAPI.load_cell_count_method`](#PostProcessingAPI.load_cell_count_method) |
| `POST` | `/api/v1/post_processing/save_cell_count_method` | [`PostProcessingAPI.save_cell_count_method`](#PostProcessingAPI.save_cell_count_method) |
| `POST` | `/api/v1/post_processing/start_build` | [`PostProcessingAPI.start_build`](#PostProcessingAPI.start_build) |
| `POST` | `/api/v1/post_processing/start_count_cells` | [`PostProcessingAPI.start_count_cells`](#PostProcessingAPI.start_count_cells) |
| `POST` | `/api/v1/post_processing/start_enhance` | [`PostProcessingAPI.start_enhance`](#PostProcessingAPI.start_enhance) |
| `POST` | `/api/v1/protocol_runner` | [`ScopeSession.protocol_runner`](#ScopeSession.protocol_runner) |
| `GET` | `/api/v1/protocol_size_advisory` | [`ScopeSession.protocol_size_advisory`](#ScopeSession.protocol_size_advisory) |
| `POST` | `/api/v1/rename_step` | [`ScopeSession.rename_step`](#ScopeSession.rename_step) |
| `POST` | `/api/v1/renew_control` | [`ScopeSession.renew_control`](#ScopeSession.renew_control) |
| `POST` | `/api/v1/retire_set_aside_settings` | [`ScopeSession.retire_set_aside_settings`](#ScopeSession.retire_set_aside_settings) |
| `POST` | `/api/v1/save_bookmark` | [`ScopeSession.save_bookmark`](#ScopeSession.save_bookmark) |
| `POST` | `/api/v1/save_protocol` | [`ScopeSession.save_protocol`](#ScopeSession.save_protocol) |
| `GET` | `/api/v1/scale_bar_enabled` | [`ScopeSession.scale_bar_enabled`](#ScopeSession.scale_bar_enabled) |
| `PUT` | `/api/v1/scale_bar_enabled` | [`ScopeSession.set_scale_bar_enabled`](#ScopeSession.set_scale_bar_enabled) |
| `GET` | `/api/v1/scope/all_labware` | [`Lumascope.all_labware`](#Lumascope.all_labware) |
| `GET` | `/api/v1/scope/all_objectives` | [`Lumascope.all_objectives`](#Lumascope.all_objectives) |
| `GET` | `/api/v1/scope/all_scope_models` | [`Lumascope.all_scope_models`](#Lumascope.all_scope_models) |
| `GET` | `/api/v1/scope/camera/applied_auto_gain_for` | [`CameraAPI.applied_auto_gain_for`](#CameraAPI.applied_auto_gain_for) |
| `GET` | `/api/v1/scope/camera/applied_exposure_ms_for` | [`CameraAPI.applied_exposure_ms_for`](#CameraAPI.applied_exposure_ms_for) |
| `GET` | `/api/v1/scope/camera/applied_gain_db_for` | [`CameraAPI.applied_gain_db_for`](#CameraAPI.applied_gain_db_for) |
| `POST` | `/api/v1/scope/camera/apply` | [`CameraAPI.apply`](#CameraAPI.apply) |
| `GET` | `/api/v1/scope/camera/auto_exposure` | [`CameraAPI.auto_exposure`](#CameraAPI.auto_exposure) |
| `PUT` | `/api/v1/scope/camera/auto_exposure` | [`CameraAPI.set_auto_exposure`](#CameraAPI.set_auto_exposure) |
| `GET` | `/api/v1/scope/camera/auto_gain` | [`CameraAPI.auto_gain`](#CameraAPI.auto_gain) |
| `GET` | `/api/v1/scope/camera/binning` | [`CameraAPI.binning`](#CameraAPI.binning) |
| `PUT` | `/api/v1/scope/camera/binning` | [`CameraAPI.set_binning`](#CameraAPI.set_binning) |
| `GET` | `/api/v1/scope/camera/black_level` | [`CameraAPI.black_level`](#CameraAPI.black_level) |
| `PUT` | `/api/v1/scope/camera/black_level` | [`CameraAPI.set_black_level`](#CameraAPI.set_black_level) |
| `GET` | `/api/v1/scope/camera/exposure_ms` | [`CameraAPI.exposure_ms`](#CameraAPI.exposure_ms) |
| `PUT` | `/api/v1/scope/camera/exposure_ms` | [`CameraAPI.set_exposure_ms`](#CameraAPI.set_exposure_ms) |
| `GET` | `/api/v1/scope/camera/frame_at_binning` | [`CameraAPI.frame_at_binning`](#CameraAPI.frame_at_binning) |
| `GET` | `/api/v1/scope/camera/frame_size` | [`CameraAPI.frame_size`](#CameraAPI.frame_size) |
| `PUT` | `/api/v1/scope/camera/frame_size` | [`CameraAPI.set_frame_size`](#CameraAPI.set_frame_size) |
| `GET` | `/api/v1/scope/camera/gain_db` | [`CameraAPI.gain_db`](#CameraAPI.gain_db) |
| `PUT` | `/api/v1/scope/camera/gain_db` | [`CameraAPI.set_gain_db`](#CameraAPI.set_gain_db) |
| `GET` | `/api/v1/scope/camera/high_conversion_gain` | [`CameraAPI.high_conversion_gain`](#CameraAPI.high_conversion_gain) |
| `PUT` | `/api/v1/scope/camera/high_conversion_gain` | [`CameraAPI.set_high_conversion_gain`](#CameraAPI.set_high_conversion_gain) |
| `GET` | `/api/v1/scope/camera/image_mode` | [`CameraAPI.image_mode`](#CameraAPI.image_mode) |
| `PUT` | `/api/v1/scope/camera/image_mode` | [`CameraAPI.set_image_mode`](#CameraAPI.set_image_mode) |
| `GET` | `/api/v1/scope/camera/line_noise_reduction` | [`CameraAPI.line_noise_reduction`](#CameraAPI.line_noise_reduction) |
| `PUT` | `/api/v1/scope/camera/line_noise_reduction` | [`CameraAPI.set_line_noise_reduction`](#CameraAPI.set_line_noise_reduction) |
| `POST` | `/api/v1/scope/camera/lock_auto_gain` | [`CameraAPI.lock_auto_gain`](#CameraAPI.lock_auto_gain) |
| `GET` | `/api/v1/scope/camera/pixel_alignment` | [`CameraAPI.pixel_alignment`](#CameraAPI.pixel_alignment) |
| `GET` | `/api/v1/scope/camera/pixel_format` | [`CameraAPI.pixel_format`](#CameraAPI.pixel_format) |
| `GET` | `/api/v1/scope/camera/read_binning` | [`CameraAPI.read_binning`](#CameraAPI.read_binning) |
| `GET` | `/api/v1/scope/camera/read_black_level` | [`CameraAPI.read_black_level`](#CameraAPI.read_black_level) |
| `GET` | `/api/v1/scope/camera/read_black_level_range` | [`CameraAPI.read_black_level_range`](#CameraAPI.read_black_level_range) |
| `GET` | `/api/v1/scope/camera/read_exposure_ms` | [`CameraAPI.read_exposure_ms`](#CameraAPI.read_exposure_ms) |
| `GET` | `/api/v1/scope/camera/read_frame_rate_fps` | [`CameraAPI.read_frame_rate_fps`](#CameraAPI.read_frame_rate_fps) |
| `GET` | `/api/v1/scope/camera/read_frame_size` | [`CameraAPI.read_frame_size`](#CameraAPI.read_frame_size) |
| `GET` | `/api/v1/scope/camera/read_gain_db` | [`CameraAPI.read_gain_db`](#CameraAPI.read_gain_db) |
| `GET` | `/api/v1/scope/camera/read_pixel_format` | [`CameraAPI.read_pixel_format`](#CameraAPI.read_pixel_format) |
| `POST` | `/api/v1/scope/camera/set_auto_gain` | [`CameraAPI.set_auto_gain`](#CameraAPI.set_auto_gain) |
| `GET` | `/api/v1/scope/camera/setting_limits` | [`CameraAPI.setting_limits`](#CameraAPI.setting_limits) |
| `GET` | `/api/v1/scope/capabilities` | [`Lumascope.capabilities`](#Lumascope.capabilities) |
| `GET` | `/api/v1/scope/channel_identity` | [`Lumascope.channel_identity`](#Lumascope.channel_identity) |
| `GET` | `/api/v1/scope/diagnostics/led_info` | [`DiagnosticsAPI.led_info`](#DiagnosticsAPI.led_info) |
| `GET` | `/api/v1/scope/diagnostics/motor_info` | [`DiagnosticsAPI.motor_info`](#DiagnosticsAPI.motor_info) |
| `GET` | `/api/v1/scope/diagnostics/read_camera_link` | [`DiagnosticsAPI.read_camera_link`](#DiagnosticsAPI.read_camera_link) |
| `GET` | `/api/v1/scope/diagnostics/read_camera_temperatures_degc` | [`DiagnosticsAPI.read_camera_temperatures_degc`](#DiagnosticsAPI.read_camera_temperatures_degc) |
| `GET` | `/api/v1/scope/diagnostics/read_usb_census` | [`DiagnosticsAPI.read_usb_census`](#DiagnosticsAPI.read_usb_census) |
| `POST` | `/api/v1/scope/illumination/led_off` | [`IlluminationAPI.led_off`](#IlluminationAPI.led_off) |
| `POST` | `/api/v1/scope/illumination/led_on` | [`IlluminationAPI.led_on`](#IlluminationAPI.led_on) |
| `GET` | `/api/v1/scope/illumination/led_states` | [`IlluminationAPI.led_states`](#IlluminationAPI.led_states) |
| `POST` | `/api/v1/scope/illumination/leds_off` | [`IlluminationAPI.leds_off`](#IlluminationAPI.leds_off) |
| `POST` | `/api/v1/scope/illumination/restore_led_state` | [`IlluminationAPI.restore_led_state`](#IlluminationAPI.restore_led_state) |
| `GET` | `/api/v1/scope/imaging/changes_in_force` | [`ImagingAPI.changes_in_force`](#ImagingAPI.changes_in_force) |
| `GET` | `/api/v1/scope/imaging/delivered_rate` | [`ImagingAPI.delivered_rate`](#ImagingAPI.delivered_rate) |
| `POST` | `/api/v1/scope/imaging/disable_streaming` | [`ImagingAPI.disable_streaming`](#ImagingAPI.disable_streaming) |
| `POST` | `/api/v1/scope/imaging/enable_streaming` | [`ImagingAPI.enable_streaming`](#ImagingAPI.enable_streaming) |
| `GET` | `/api/v1/scope/imaging/read_streaming` | [`ImagingAPI.read_streaming`](#ImagingAPI.read_streaming) |
| `GET` | `/api/v1/scope/imaging/significant_bits` | [`ImagingAPI.significant_bits`](#ImagingAPI.significant_bits) |
| `GET` | `/api/v1/scope/labware` | [`Lumascope.labware`](#Lumascope.labware) |
| `GET` | `/api/v1/scope/motion/axes_without_position` | [`MotionAPI.axes_without_position`](#MotionAPI.axes_without_position) |
| `GET` | `/api/v1/scope/motion/axis_limits` | [`MotionAPI.axis_limits`](#MotionAPI.axis_limits) |
| `GET` | `/api/v1/scope/motion/axis_positions` | [`MotionAPI.axis_positions`](#MotionAPI.axis_positions) |
| `GET` | `/api/v1/scope/motion/jog_step_um` | [`MotionAPI.jog_step_um`](#MotionAPI.jog_step_um) |
| `GET` | `/api/v1/scope/motion/positions_to_keep` | [`MotionAPI.positions_to_keep`](#MotionAPI.positions_to_keep) |
| `GET` | `/api/v1/scope/motion/read_interlocks` | [`MotionAPI.read_interlocks`](#MotionAPI.read_interlocks) |
| `POST` | `/api/v1/scope/motion/set_precision_mode` | [`MotionAPI.set_precision_mode`](#MotionAPI.set_precision_mode) |
| `POST` | `/api/v1/scope/motion/start_center_on` | [`MotionAPI.start_center_on`](#MotionAPI.start_center_on) |
| `POST` | `/api/v1/scope/motion/start_home` | [`MotionAPI.start_home`](#MotionAPI.start_home) |
| `POST` | `/api/v1/scope/motion/start_jog` | [`MotionAPI.start_jog`](#MotionAPI.start_jog) |
| `POST` | `/api/v1/scope/motion/start_move_to_plate` | [`MotionAPI.start_move_to_plate`](#MotionAPI.start_move_to_plate) |
| `POST` | `/api/v1/scope/motion/start_move_to_plate_nearest` | [`MotionAPI.start_move_to_plate_nearest`](#MotionAPI.start_move_to_plate_nearest) |
| `POST` | `/api/v1/scope/motion/start_move_to_well` | [`MotionAPI.start_move_to_well`](#MotionAPI.start_move_to_well) |
| `POST` | `/api/v1/scope/motion/start_move_turret` | [`MotionAPI.start_move_turret`](#MotionAPI.start_move_turret) |
| `POST` | `/api/v1/scope/motion/start_move_xy` | [`MotionAPI.start_move_xy`](#MotionAPI.start_move_xy) |
| `POST` | `/api/v1/scope/motion/start_move_xy_by` | [`MotionAPI.start_move_xy_by`](#MotionAPI.start_move_xy_by) |
| `POST` | `/api/v1/scope/motion/start_move_z` | [`MotionAPI.start_move_z`](#MotionAPI.start_move_z) |
| `POST` | `/api/v1/scope/motion/start_move_z_by` | [`MotionAPI.start_move_z_by`](#MotionAPI.start_move_z_by) |
| `POST` | `/api/v1/scope/motion/stop_motion` | [`MotionAPI.stop_motion`](#MotionAPI.stop_motion) |
| `GET` | `/api/v1/scope/motion/target_positions` | [`MotionAPI.target_positions`](#MotionAPI.target_positions) |
| `GET` | `/api/v1/scope/motion/turret_status` | [`MotionAPI.turret_status`](#MotionAPI.turret_status) |
| `GET` | `/api/v1/scope/motion_expected` | [`Lumascope.motion_expected`](#Lumascope.motion_expected) |
| `GET` | `/api/v1/scope/objective` | [`Lumascope.objective`](#Lumascope.objective) |
| `GET` | `/api/v1/scope/runtime_state/frame_point_distance` | [`RuntimeState.frame_point_distance`](#RuntimeState.frame_point_distance) |
| `GET` | `/api/v1/scope/runtime_state/frame_point_plate` | [`RuntimeState.frame_point_plate`](#RuntimeState.frame_point_plate) |
| `GET` | `/api/v1/scope/runtime_state/optics_status` | [`RuntimeState.optics_status`](#RuntimeState.optics_status) |
| `GET` | `/api/v1/scope/runtime_state/pixel_size_um` | [`RuntimeState.pixel_size_um`](#RuntimeState.pixel_size_um) |
| `GET` | `/api/v1/scope/runtime_state/plate_to_stage` | [`RuntimeState.plate_to_stage`](#RuntimeState.plate_to_stage) |
| `GET` | `/api/v1/scope/runtime_state/stage_offset` | [`RuntimeState.stage_offset`](#RuntimeState.stage_offset) |
| `GET` | `/api/v1/scope/runtime_state/stage_to_plate` | [`RuntimeState.stage_to_plate`](#RuntimeState.stage_to_plate) |
| `POST` | `/api/v1/scope/simulation/answer_model` | [`SimulationAPI.answer_model`](#SimulationAPI.answer_model) |
| `POST` | `/api/v1/scope/simulation/bind_camera_usb_driver` | [`SimulationAPI.bind_camera_usb_driver`](#SimulationAPI.bind_camera_usb_driver) |
| `POST` | `/api/v1/scope/simulation/clear` | [`SimulationAPI.clear`](#SimulationAPI.clear) |
| `POST` | `/api/v1/scope/simulation/delay_delivery` | [`SimulationAPI.delay_delivery`](#SimulationAPI.delay_delivery) |
| `POST` | `/api/v1/scope/simulation/delay_reply` | [`SimulationAPI.delay_reply`](#SimulationAPI.delay_reply) |
| `POST` | `/api/v1/scope/simulation/drop_replies` | [`SimulationAPI.drop_replies`](#SimulationAPI.drop_replies) |
| `POST` | `/api/v1/scope/simulation/fail_home` | [`SimulationAPI.fail_home`](#SimulationAPI.fail_home) |
| `POST` | `/api/v1/scope/simulation/hold_axis` | [`SimulationAPI.hold_axis`](#SimulationAPI.hold_axis) |
| `GET` | `/api/v1/scope/simulation/injected` | [`SimulationAPI.injected`](#SimulationAPI.injected) |
| `POST` | `/api/v1/scope/simulation/interlock` | [`SimulationAPI.interlock`](#SimulationAPI.interlock) |
| `POST` | `/api/v1/scope/simulation/light_outside` | [`SimulationAPI.light_outside`](#SimulationAPI.light_outside) |
| `POST` | `/api/v1/scope/simulation/reboot` | [`SimulationAPI.reboot`](#SimulationAPI.reboot) |
| `POST` | `/api/v1/scope/simulation/refuse_camera_read` | [`SimulationAPI.refuse_camera_read`](#SimulationAPI.refuse_camera_read) |
| `POST` | `/api/v1/scope/simulation/refuse_camera_write` | [`SimulationAPI.refuse_camera_write`](#SimulationAPI.refuse_camera_write) |
| `POST` | `/api/v1/scope/simulation/refuse_led_write` | [`SimulationAPI.refuse_led_write`](#SimulationAPI.refuse_led_write) |
| `POST` | `/api/v1/scope/simulation/refuse_stream_start` | [`SimulationAPI.refuse_stream_start`](#SimulationAPI.refuse_stream_start) |
| `POST` | `/api/v1/scope/simulation/remove_camera` | [`SimulationAPI.remove_camera`](#SimulationAPI.remove_camera) |
| `POST` | `/api/v1/scope/simulation/replug` | [`SimulationAPI.replug`](#SimulationAPI.replug) |
| `POST` | `/api/v1/scope/simulation/silence` | [`SimulationAPI.silence`](#SimulationAPI.silence) |
| `POST` | `/api/v1/scope/simulation/slow_next_stop` | [`SimulationAPI.slow_next_stop`](#SimulationAPI.slow_next_stop) |
| `POST` | `/api/v1/scope/simulation/stall_stream` | [`SimulationAPI.stall_stream`](#SimulationAPI.stall_stream) |
| `POST` | `/api/v1/scope/simulation/unplug` | [`SimulationAPI.unplug`](#SimulationAPI.unplug) |
| `POST` | `/api/v1/scope/simulation/unsilence` | [`SimulationAPI.unsilence`](#SimulationAPI.unsilence) |
| `POST` | `/api/v1/scope/simulation/withhold_chunk` | [`SimulationAPI.withhold_chunk`](#SimulationAPI.withhold_chunk) |
| `GET` | `/api/v1/scope/unconnected_parts` | [`Lumascope.unconnected_parts`](#Lumascope.unconnected_parts) |
| `GET` | `/api/v1/selected_model` | [`ScopeSession.selected_model`](#ScopeSession.selected_model) |
| `PUT` | `/api/v1/selected_model` | [`ScopeSession.select_model`](#ScopeSession.select_model) |
| `POST` | `/api/v1/set_protocol_capture_root` | [`ScopeSession.set_protocol_capture_root`](#ScopeSession.set_protocol_capture_root) |
| `POST` | `/api/v1/set_protocol_labware` | [`ScopeSession.set_protocol_labware`](#ScopeSession.set_protocol_labware) |
| `POST` | `/api/v1/set_protocol_schedule` | [`ScopeSession.set_protocol_schedule`](#ScopeSession.set_protocol_schedule) |
| `POST` | `/api/v1/set_step_autofocus` | [`ScopeSession.set_step_autofocus`](#ScopeSession.set_step_autofocus) |
| `GET` | `/api/v1/setting` | [`ScopeSession.setting`](#ScopeSession.setting) |
| `POST` | `/api/v1/show_channel` | [`ScopeSession.show_channel`](#ScopeSession.show_channel) |
| `GET` | `/api/v1/shown_channel` | [`ScopeSession.shown_channel`](#ScopeSession.shown_channel) |
| `POST` | `/api/v1/start_go_to_bookmark` | [`ScopeSession.start_go_to_bookmark`](#ScopeSession.start_go_to_bookmark) |
| `POST` | `/api/v1/start_go_to_channel_focus` | [`ScopeSession.start_go_to_channel_focus`](#ScopeSession.start_go_to_channel_focus) |
| `POST` | `/api/v1/start_go_to_step` | [`ScopeSession.start_go_to_step`](#ScopeSession.start_go_to_step) |
| `POST` | `/api/v1/start_make_logs_zip` | [`ScopeSession.start_make_logs_zip`](#ScopeSession.start_make_logs_zip) |
| `POST` | `/api/v1/start_make_support_report` | [`ScopeSession.start_make_support_report`](#ScopeSession.start_make_support_report) |
| `POST` | `/api/v1/start_select_objective` | [`ScopeSession.start_select_objective`](#ScopeSession.start_select_objective) |
| `GET` | `/api/v1/status` | [`ScopeSession.status`](#ScopeSession.status) |
| `POST` | `/api/v1/take_control` | [`ScopeSession.take_control`](#ScopeSession.take_control) |
| `GET` | `/api/v1/tiling_config` | [`ScopeSession.tiling_config`](#ScopeSession.tiling_config) |
| `GET` | `/api/v1/turret_objective` | [`ScopeSession.turret_objective`](#ScopeSession.turret_objective) |
| `PUT` | `/api/v1/turret_objective` | [`ScopeSession.assign_turret_objective`](#ScopeSession.assign_turret_objective) |
| `GET` | `/api/v1/turret_slot_questions` | [`ScopeSession.turret_slot_questions`](#ScopeSession.turret_slot_questions) |
| `POST` | `/api/v1/update_settings` | [`ScopeSession.update_settings`](#ScopeSession.update_settings) |
| `POST` | `/api/v1/update_step` | [`ScopeSession.update_step`](#ScopeSession.update_step) |

## Events

How a listener is registered is in [Events and listeners](guide/python.md#events-and-listeners), and how REST carries an event in [The event stream](guide/rest.md#the-event-stream).

Each event, the member or `RunEvents` field that delivers it, its record (whose fields are the callback's arguments, in order), and what carries it to a REST client.

| Event | Delivered by | Record | Over REST |
|---|---|---|---|
| `files_written` | [`RunEvents.files_written`](#RunEvents.files_written) | [`FilesWritten`](#FilesWritten) | event stream |
| `frame` | [`ImagingAPI.add_frame_listener`](#ImagingAPI.add_frame_listener) | [`FrameDelivered`](#FrameDelivered) | live view ([The live view and files](guide/rest.md#the-live-view-and-files)) |
| `frame_captured` | [`RunEvents.frame_captured`](#RunEvents.frame_captured) | [`FrameCaptured`](#FrameCaptured) | not sent; a run's images are its files ([The live view and files](guide/rest.md#the-live-view-and-files)) |
| `led` | [`IlluminationAPI.add_led_listener`](#IlluminationAPI.add_led_listener) | [`LedReading`](#LedReading) | event stream |
| `outcome` | [`ScopeSession.add_outcome_listener`](#ScopeSession.add_outcome_listener) | [`Notification`](#Notification) | event stream |
| `position` | [`MotionAPI.add_position_listener`](#MotionAPI.add_position_listener) | [`PositionChanged`](#PositionChanged) | event stream |
| `run_ended` | [`RunEvents.run_ended`](#RunEvents.run_ended) | [`RunEnded`](#RunEnded) | event stream |
| `scan_ended` | [`RunEvents.scan_ended`](#RunEvents.scan_ended) | [`ScanEnded`](#ScanEnded) | event stream |
| `scan_started` | [`RunEvents.scan_started`](#RunEvents.scan_started) | [`ScanStarted`](#ScanStarted) | event stream |
| `settings` | [`ScopeSession.add_settings_listener`](#ScopeSession.add_settings_listener) | [`SettingsChanged`](#SettingsChanged) | event stream |
| `shown_channel` | [`ScopeSession.add_shown_channel_listener`](#ScopeSession.add_shown_channel_listener) | [`ShownChannel`](#ShownChannel) | event stream |
| `status` | [`ScopeSession.add_status_listener`](#ScopeSession.add_status_listener) | [`Status`](#Status) | event stream |
| `step_started` | [`RunEvents.step_started`](#RunEvents.step_started) | [`StepStarted`](#StepStarted) | event stream |
| `turret` | [`MotionAPI.add_turret_listener`](#MotionAPI.add_turret_listener) | [`TurretChanged`](#TurretChanged) | event stream |
| `video_progress` | [`RunEvents.video_progress`](#RunEvents.video_progress) | [`VideoProgress`](#VideoProgress) | event stream |

The events the event stream sends of its own, which no member delivers.

| Event | What it says |
|---|---|
| `closing` | The server is closing; the read ends. |
| `job_ended` | A job, as `GET /api/v1/jobs/<id>` reads it once it has ended. |
| `reset` | The buffer has moved past a reconnecting reader's `Last-Event-ID`; `status` follows. |

## Saved-file facts

What a saved file holds is in [Saved files](guide/captures-and-files.md#saved-files).

Every fact a saved file's record can state, by its key, in the order the writer writes them: what it means, or the field of the frame's record that says, and its kind, what it describes:

- `capture`: the one frame: its time, its id, how it was judged; a derived file states none.
- `channel`: a channel's settings and light; a derived file states it only on its inputs' channel.
- `shared`: the scope, the objective, the plate and the place; a derived file states it as all its inputs state it.
- `file`: the file itself, set by whoever writes it, never read from an input.

Then its key in the file's Plane block, the unit written beside it, whether a sum of frames drops it, the fields of a structured fact, and every other key a shipped file states it under. A file states a field only when it has a value, and shows a person each field as its own `key.field` pair (`labware.well_label`; an entry of a keyed fact `key.<key>.field`). A former key is either read back, from a recorded frame or an OME file's annotation an older build wrote, into the record under today's key and fields, or appears only in the file's view, the pairs a person reads, and is read by a person's own reader as the same fact.

| Key | Means | Kind | Plane key | Unit | Dropped by a sum | Fields | Formerly |
|---|---|---|---|---|---|---|---|
| `objective` | The objective the frame was taken through, as the objective catalog publishes it. | shared | `Objective` | -- | no | `id`, `description`, `manufacturer`, `short_name`, `magnification`, `focal_length_mm`, `numerical_aperture`, `depth_of_field_um`, `working_distance_mm`, `autofocus_step_min_um`, `autofocus_step_max_um`, `autofocus_half_range_um`, `jog_z_fine_um`, `jog_z_coarse_um`, `jog_xy_fine_um`, `jog_xy_coarse_um`, `focus_peak_fwhm_dense_um` | -- |
| `plate_pos_mm` | The stage's position in plate coordinates when the frame was taken, in mm. | shared | -- | -- | no | `x`, `y` | -- |
| `z_um` | The Z axis's position when the frame was taken. | shared | `PositionZ` | um | no | -- | `z_pos_um` through 4.0.0-beta48, in the view only |
| `illumination_ma` | The current the named channel's LED was driven at for the grab; absent when it was off. | channel | `Illumination` | mA | no | -- | -- |
| `illumination_by_channel_ma` | Every LED lit for the grab, its current by the channel it lights; a lit LED no channel names is left out. | channel | `IlluminationByChannel` | mA | no | keyed by channel name | -- |
| `illumination_timing` | [`FrameRecord.illumination_timing`](#FrameRecord.illumination_timing) | channel | `IlluminationTiming` | -- | no | -- | -- |
| `exposure_ms` | [`FrameRecord.exposure_ms`](#FrameRecord.exposure_ms) | channel | `ExposureTime` | ms | no | -- | `exposure_time_ms` through 4.0.0-beta48, in the view only |
| `gain_db` | [`FrameRecord.gain_db`](#FrameRecord.gain_db) | channel | `Gain` | dB | no | -- | -- |
| `black_level` | [`FrameRecord.black_level`](#FrameRecord.black_level) | channel | `BlackLevel` | -- | no | -- | -- |
| `frames_summed` | [`FrameRecord.frames_summed`](#FrameRecord.frames_summed) | channel | `FramesSummed` | -- | yes | -- | -- |
| `binning_size` | [`FrameRecord.binning_size`](#FrameRecord.binning_size) | shared | `Binning` | -- | no | -- | -- |
| `timestamp_iso` | When the frame was taken, an ISO 8601 time to the microsecond, on the clock `timestamp_source` names. | capture | `Timestamp` | -- | no | -- | -- |
| `timestamp_source` | The clock `timestamp_iso` was read from, a `TimestampSource` value. | capture | `TimestampSource` | -- | no | -- | -- |
| `camera_timestamp_ticks` | [`FrameRecord.camera_timestamp_ticks`](#FrameRecord.camera_timestamp_ticks) | capture | `TimestampCameraTicks` | -- | no | -- | `timestamp_camera_ticks` through 4.0.0-beta48, read back |
| `camera_timestamp_tick_hz` | [`FrameRecord.camera_timestamp_tick_hz`](#FrameRecord.camera_timestamp_tick_hz) | capture | `TimestampCameraTickHz` | -- | no | -- | `timestamp_camera_tick_hz` through 4.0.0-beta48, read back |
| `frame_id` | [`FrameRecord.frame_id`](#FrameRecord.frame_id) | capture | `FrameID` | -- | no | -- | -- |
| `judgments` | [`FrameRecord.judgments`](#FrameRecord.judgments) | capture | `FrameValidity` | -- | no | keyed by judgment index: `source`, `counts`, `frames_after`, `after_write_ms`, `skip`, `counted_by`, `after_in_force_ms`, `ended_after` | `frame_validity` through 4.0.0-beta48, in the view only |
| `saturated_fraction` | [`FrameRecord.saturated_fraction`](#FrameRecord.saturated_fraction) | capture | `SaturatedFraction` | -- | no | -- | -- |
| `dark` | [`FrameRecord.dark`](#FrameRecord.dark) | capture | `Dark` | -- | no | -- | -- |
| `held_a_channel` | Whether the camera held a channel's stored settings for the frame: false after a raw gain or exposure write; which channel is `held_channel`. | capture | `CameraHeldAChannel` | -- | no | -- | `camera_held_a_channel` through 4.0.0-beta48, in the view only |
| `held_channel` | [`FrameRecord.held_channel`](#FrameRecord.held_channel) | capture | `CameraHeldChannel` | -- | no | -- | `camera_held_channel` through 4.0.0-beta48, in the view only |
| `fallback_focus` | Why the step's autofocus did not focus, in its failure's words, on a frame taken where the failed autofocus left the stage; absent on a focused frame. | capture | `FallbackFocus` | -- | no | -- | -- |
| `recording_frame` | A recorded frame's number in its recording. | capture | `RecordingFrame` | -- | no | -- | `frame_num` through 4.0.0-beta38, read back |
| `stage_moving` | Whether an axis was moving or homing as a recorded frame arrived, after its exposure. | capture | `StageMoving` | -- | no | -- | -- |
| `channel` | The channel the frame was taken on, by its name; on a derived file the channel it was built for, or `Composite`. | file | -- | -- | no | -- | -- |
| `channel_display` | The channel as a person reads it: a fluorescence channel's excitation (`488 nm`), any other channel's name on the unit. | channel | -- | -- | no | -- | -- |
| `excitation_nm` | The channel's excitation wavelength, in nm; absent for a channel with none. | channel | -- | -- | no | -- | -- |
| `filterset` | The unit's filter set, `ChannelIdentity.filterset`. | shared | -- | -- | no | -- | -- |
| `pixel_size_um` | The size of one pixel at the sample, in um, with the binning folded in; None when a derived file's inputs agree on no scale. | shared | -- | -- | no | -- | -- |
| `instrument` | The scope: its manufacturer, its model, its motor board's serial number and its camera's model. | shared | -- | -- | no | `manufacturer`, `model`, `serial_number`, `camera_model` | -- |
| `labware` | The labware the frame was taken on, by its catalog id, with the well it was taken over when there was one; labware with no wells states none. | shared | -- | -- | no | `id`, `rows`, `columns`, `standard`, `well_label` | `plate` through 4.0.0-beta48, `name` as `id`, read back |
| `datetime` | The TIFF DateTime tag's time: a capture's instant, as `timestamp_iso`; a derived file's build time. | file | -- | -- | no | -- | -- |
| `significant_bits` | How many of each pixel's bits carry data, in a container that may hold more; a derived file states its inputs'. | file | -- | -- | no | -- | -- |
| `algorithm` | The algorithm a derived file was made by, so a reader can tell a fallback montage from a registered stitch. | file | -- | -- | no | -- | -- |

## Settings

Every setting a new install holds, by its path: its value on a new install, its kind, what a write of it takes, and how it is written. A setting a member writes means what its member's entry says; the others' meanings are in the last column. [`update_settings`](#ScopeSession.update_settings) writes the rest, a preference by any client even while another holds the control session; one the installation sets is refused to every write. A camera or LED limit is not a range here: a value past the attached hardware's is clamped at the write and told. `<channel>` is any of `BF`, `PC`, `DF`, `Ex405`, `Ex488`, `Ex550`, `Ex589`, `Ex640`, `Lumi`; a channel's settings are written together by [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings), each as the field named.

| Path | New install | Kind | Takes | Written by | Meaning |
|---|---|---|---|---|---|
| <a id="setting.microscope"></a>`microscope` | `"LS850"` | string | -- | [`ScopeSession.select_model`](#ScopeSession.select_model) | -- |
| <a id="setting.simulator_tier"></a>`simulator_tier` | `"realistic"` | string | one of `fast`, `firmware`, `realistic` | [`update_settings`](#ScopeSession.update_settings) | How a simulated scope is built: `fast`, Python stand-ins for the boards with no timing; `firmware`, the production driver on the motor board's own firmware, its motors moving at once; `realistic`, the same with moves and the camera taking real time. Read when the session is created; `fast` where this computer has no MicroPython runtime for the others. |
| <a id="setting.image_mode"></a>`image_mode` | `"8bit"` | string | one of `8bit`, `12bit_scientific`, `12bit_scaled`, `12bit_false_color_rgb` | [`CameraAPI.set_image_mode`](#CameraAPI.set_image_mode) | -- |
| <a id="setting.image_output_format.live"></a>`image_output_format.live` | `"TIFF"` | string | one of `TIFF`, `OME-TIFF`, `JPG` | [`update_settings`](#ScopeSession.update_settings) | The format a still is saved in, and each frame of a manual recording saved as frames. |
| <a id="setting.image_output_format.sequenced"></a>`image_output_format.sequenced` | `"TIFF"` | string | one of `TIFF`, `OME-TIFF`, `JPG`, `OME-TIFF Hyperstack` | [`update_settings`](#ScopeSession.update_settings) | The format a run saves its images in, and each frame of a run's recording saved as frames; a composite run whose format cannot be merged saves OME-TIFF and logs it. |
| <a id="setting.jpg_quality"></a>`jpg_quality` | `90` | number | a whole number between 1 and 100 | [`update_settings`](#ScopeSession.update_settings) | The JPEG quality a still or run image saved as JPG is encoded at; higher keeps more detail in a larger file. |
| <a id="setting.separate_folder_per_channel"></a>`separate_folder_per_channel` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Stills and a run's images saved in a folder per channel, named for it; off for an autofocus scan. |
| <a id="setting.stage_offset.x"></a>`stage_offset.x` | `5500.0` | number | any finite number; a move past travel is refused ([`MotionAPI.axis_limits`](#MotionAPI.axis_limits)) | [`update_settings`](#ScopeSession.update_settings) | Where the plate is mounted on the stage along X, in um: the offset between plate and stage coordinates. |
| <a id="setting.stage_offset.y"></a>`stage_offset.y` | `4000.0` | number | any finite number; a move past travel is refused ([`MotionAPI.axis_limits`](#MotionAPI.axis_limits)) | [`update_settings`](#ScopeSession.update_settings) | Where the plate is mounted on the stage along Y, in um: the offset between plate and stage coordinates. |
| <a id="setting.objective_id"></a>`objective_id` | `"20x Oly"` | string | -- | [`ScopeSession.start_select_objective`](#ScopeSession.start_select_objective) | -- |
| <a id="setting.objective_confirmed"></a>`objective_confirmed` | `null` | bool or string or null | -- | [`ScopeSession.confirm_objective`](#ScopeSession.confirm_objective) | -- |
| <a id="setting.turret_objectives.1"></a>`turret_objectives.1` | `null` | string or null | -- | [`ScopeSession.assign_turret_objective`](#ScopeSession.assign_turret_objective) | -- |
| <a id="setting.turret_objectives.2"></a>`turret_objectives.2` | `null` | string or null | -- | [`ScopeSession.assign_turret_objective`](#ScopeSession.assign_turret_objective) | -- |
| <a id="setting.turret_objectives.3"></a>`turret_objectives.3` | `null` | string or null | -- | [`ScopeSession.assign_turret_objective`](#ScopeSession.assign_turret_objective) | -- |
| <a id="setting.turret_objectives.4"></a>`turret_objectives.4` | `null` | string or null | -- | [`ScopeSession.assign_turret_objective`](#ScopeSession.assign_turret_objective) | -- |
| <a id="setting.frame.width"></a>`frame.width` | `1900` | number | -- | [`CameraAPI.set_frame_size`](#CameraAPI.set_frame_size) | -- |
| <a id="setting.frame.height"></a>`frame.height` | `1900` | number | -- | [`CameraAPI.set_frame_size`](#CameraAPI.set_frame_size) | -- |
| <a id="setting.frame.native_width"></a>`frame.native_width` | `1900` | number | -- | [`CameraAPI.set_frame_size`](#CameraAPI.set_frame_size) | -- |
| <a id="setting.frame.native_height"></a>`frame.native_height` | `1900` | number | -- | [`CameraAPI.set_frame_size`](#CameraAPI.set_frame_size) | -- |
| <a id="setting.live_folder"></a>`live_folder` | `"./capture"` | string | -- | [`ScopeSession.set_live_folder`](#ScopeSession.set_live_folder), in-process: the application hosting the scope only | -- |
| <a id="setting.bookmark.x"></a>`bookmark.x` | `14.38` | number | -- | [`ScopeSession.save_bookmark`](#ScopeSession.save_bookmark) | -- |
| <a id="setting.bookmark.y"></a>`bookmark.y` | `11.24` | number | -- | [`ScopeSession.save_bookmark`](#ScopeSession.save_bookmark) | -- |
| <a id="setting.bookmark.z"></a>`bookmark.z` | `4950.0` | number | -- | [`ScopeSession.save_bookmark`](#ScopeSession.save_bookmark) | -- |
| <a id="setting.zstack.step_size"></a>`zstack.step_size` | `0` | number | at least 0 | [`update_settings`](#ScopeSession.update_settings) | The spacing between the slices of a z-stack, in um; 0, the new-install value, is no stack, and stacking is refused. |
| <a id="setting.zstack.range"></a>`zstack.range` | `0` | number | at least 0 | [`update_settings`](#ScopeSession.update_settings) | The Z extent a z-stack covers, in um; 0, the new-install value, is no stack, and stacking is refused. |
| <a id="setting.zstack.position"></a>`zstack.position` | `"center"` | string | one of `top`, `center`, `bottom` | [`update_settings`](#ScopeSession.update_settings) | Where a step's Z sits in its z-stack: at the stack's top, center or bottom. |
| <a id="setting.protocol.period"></a>`protocol.period` | `20` | number | 0 (one scan) or at least one second | [`update_settings`](#ScopeSession.update_settings) | The time between a new protocol's scans, in minutes; a protocol loaded keeps its own. |
| <a id="setting.protocol.duration"></a>`protocol.duration` | `48` | number | 0 (one scan) or more | [`update_settings`](#ScopeSession.update_settings) | How long a new protocol's run lasts, in hours; a protocol loaded keeps its own. |
| <a id="setting.protocol.labware"></a>`protocol.labware` | `"96 well microplate"` | string | -- | [`ScopeSession.select_labware`](#ScopeSession.select_labware) | -- |
| <a id="setting.protocol.filepath"></a>`protocol.filepath` | `"./data/new_default_protocol.tsv"` | string | -- | the application hosting the scope only | -- |
| <a id="setting.protocol.autogain.target_brightness"></a>`protocol.autogain.target_brightness` | `0.3` | number | above 0 and at most 1 | [`update_settings`](#ScopeSession.update_settings) | The brightness auto-gain drives a frame to, as a fraction of full scale, in the live view and in a run alike. |
| <a id="setting.protocol.autogain.min_gain_db"></a>`protocol.autogain.min_gain_db` | `0.0` | number | at least 0 | [`update_settings`](#ScopeSession.update_settings) | The lowest gain auto-gain may set, in dB, in the live view and in a run alike. |
| <a id="setting.protocol.autogain.max_gain_db"></a>`protocol.autogain.max_gain_db` | `20.0` | number | at least 0 | [`update_settings`](#ScopeSession.update_settings) | The highest gain auto-gain may set, in dB, in the live view and in a run alike. |
| <a id="setting.binning.size"></a>`binning.size` | `"1x1"` | string | a square label 'NxN', N a whole number of at least 1 | [`CameraAPI.set_binning`](#CameraAPI.set_binning) | -- |
| <a id="setting.camera.high_conversion_gain"></a>`camera.high_conversion_gain` | `false` | bool | -- | [`CameraAPI.set_high_conversion_gain`](#CameraAPI.set_high_conversion_gain) | -- |
| <a id="setting.camera.line_noise_reduction"></a>`camera.line_noise_reduction` | `false` | bool | -- | [`CameraAPI.set_line_noise_reduction`](#CameraAPI.set_line_noise_reduction) | -- |
| <a id="setting.logging.default.level"></a>`logging.default.level` | `"VERBOSE"` | string | a log level, in any case: CRITICAL, DEBUG, ERROR, FATAL, INFO, NOTICE, NOTSET, VERBOSE, WARN, WARNING | [`update_settings`](#ScopeSession.update_settings) | The level of the main, serial, camera and API logs; DEBUG instead while `debug_mode` is on. |
| <a id="setting.logging.autofocus"></a>`logging.autofocus` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Each autofocus step's focus score logged. |
| <a id="setting.mode"></a>`mode` | `"normal"` | string | -- | the installation's settings file only | `engineering` starts the GUI in engineering mode: a still or run image on a turret scope names its slot, and system metrics are logged each minute. Read by the GUI alone. |
| <a id="setting.debug_mode"></a>`debug_mode` | `false` | bool | -- | the installation's settings file only | Every log at DEBUG from its first line, in place of `logging.default.level`; read before the settings are prepared. |
| <a id="setting.focus_score_enabled"></a>`focus_score_enabled` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings), a preference | The GUI's live view computes and shows each frame's focus score; autofocus is not changed. |
| <a id="setting.profile_trace_enabled"></a>`profile_trace_enabled` | `false` | bool | -- | the installation's settings file only | Timing traces (serial commands, motion polls, frame readiness, camera callbacks, lock waits) written as CSV; read when the session is created, and never turned off in the process. |
| <a id="setting.profile_trace_output_dir"></a>`profile_trace_output_dir` | `null` | string or null | -- | the installation's settings file only | The folder the timing traces are written to; null, the installation's `logs/profile`. |
| <a id="setting.memory_profile_enabled"></a>`memory_profile_enabled` | `false` | bool | -- | the installation's settings file only | Resident memory logged on a cadence, and the top allocators at fixed points; read when the session is created. |
| <a id="setting.memory_profile_interval_s"></a>`memory_profile_interval_s` | `5.0` | number | above 0 | the installation's settings file only | How often the memory profiler samples, in seconds. |
| <a id="setting.preview_host_downscale"></a>`preview_host_downscale` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings), a preference | The GUI's live view shrinks each frame on the CPU before it is drawn, in place of the GPU scaling the whole frame, for a computer whose full-size upload stutters. |
| <a id="setting.profiling.handle_trace_enabled"></a>`profiling.handle_trace_enabled` | `false` | bool | true or false | the installation's settings file only | The growth in the process's open handles logged around saves and camera calls; read when the session is created. |
| <a id="setting.profiling.open_files_enabled"></a>`profiling.open_files_enabled` | `false` | bool | true or false | the installation's settings file only | The process's open-file count in each system-metrics line. |
| <a id="setting.profiling.metrics_interval_s"></a>`profiling.metrics_interval_s` | `null` | number or null | None, or above 0 | the installation's settings file only | How often system metrics are logged, in seconds; null, hourly, or each minute in engineering mode. |
| <a id="setting.scale_bar.enabled"></a>`scale_bar.enabled` | `false` | bool | -- | [`ScopeSession.set_scale_bar_enabled`](#ScopeSession.set_scale_bar_enabled) | -- |
| <a id="setting.quick_enhance.auto_levels_enabled"></a>`quick_enhance.auto_levels_enabled` | `true` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Quick Enhance stretches an image's 1st to 99th percentile of brightness to the full range. |
| <a id="setting.quick_enhance.gamma_enabled"></a>`quick_enhance.gamma_enabled` | `true` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Quick Enhance applies a gamma of 0.9 after the stretch, lifting the midtones; skipped for a flat image. |
| <a id="setting.quick_enhance.illumination_correction_enabled"></a>`quick_enhance.illumination_correction_enabled` | `true` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Quick Enhance divides out a brightness plane fitted across the field, flattening uneven illumination. |
| <a id="setting.quick_enhance.denoise_enabled"></a>`quick_enhance.denoise_enabled` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Quick Enhance applies a 3-pixel median filter. |
| <a id="setting.quick_enhance.sharpen_enabled"></a>`quick_enhance.sharpen_enabled` | `true` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Quick Enhance sharpens the signal with an unsharp mask, leaving the background as it is. |
| <a id="setting.video_recording_format"></a>`video_recording_format` | `"mp4"` | string | one of `mp4`, `frames`, `hyperstack` | [`update_settings`](#ScopeSession.update_settings) | How a recording, manual or a run's, is saved: `mp4` one video; `frames` a folder of frame files and their manifest; `hyperstack` the frames and an OME-TIFF hyperstack built from them. |
| <a id="setting.motion.acceleration_max_pct"></a>`motion.acceleration_max_pct` | `100` | number | a whole number between 1 and 100 | the application hosting the scope only | -- |
| <a id="setting.motion.restore_after_home"></a>`motion.restore_after_home` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | A home puts the turret back on its slot and Z at its target, each when its position was known before the home; X and Y are never put back. Read when a home names no `put_back`. |
| <a id="setting.video.max_fps"></a>`video.max_fps` | `0` | number | between 0 and 200 | [`update_settings`](#ScopeSession.update_settings) | The highest rate a recording, manual or a run's, samples at, in frames per second; 0 keeps every frame the camera delivers. |
| <a id="setting.video.max_duration_s"></a>`video.max_duration_s` | `300` | number | between 1 and 3600 | [`update_settings`](#ScopeSession.update_settings) | How long a manual recording runs before it stops, in seconds; a run's recording takes its step's own. |
| <a id="setting.video.timestamp_overlay"></a>`video.timestamp_overlay` | `true` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Each frame's time burned into a recording saved as MP4, manual or a run's; frames saved as files carry none. |
| <a id="setting.show_tooltips"></a>`show_tooltips` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings), a preference | The GUI shows a control's tooltip while the pointer rests on it. |
| <a id="setting.live_view_fps"></a>`live_view_fps` | `30` | number | between 0 and 60 | [`update_settings`](#ScopeSession.update_settings), a preference | The most frames per second the GUI's live view draws; 0 draws every frame. |
| <a id="setting.capture_shown_s"></a>`capture_shown_s` | `2` | number | a whole number between 1 and 10 | [`update_settings`](#ScopeSession.update_settings), a preference | How long the GUI shows a still or a run's composite just taken before the live view returns, in seconds. |
| <a id="setting.ag_ae_max_exposure_ms.transmitted"></a>`ag_ae_max_exposure_ms.transmitted` | `50.0` | number | at least 0.1 | [`update_settings`](#ScopeSession.update_settings) | The longest exposure auto-gain may set on a transmitted-light channel, in ms. |
| <a id="setting.ag_ae_max_exposure_ms.fluorescence"></a>`ag_ae_max_exposure_ms.fluorescence` | `200.0` | number | at least 1 | [`update_settings`](#ScopeSession.update_settings) | The longest exposure auto-gain may set on a fluorescence channel, and on any channel neither transmitted nor luminescence, in ms. |
| <a id="setting.ag_ae_max_exposure_ms.luminescence"></a>`ag_ae_max_exposure_ms.luminescence` | `1000.0` | number | at least 1 | [`update_settings`](#ScopeSession.update_settings) | The longest exposure auto-gain may set on a luminescence channel, in ms. |
| <a id="setting.tiling_overlap_percent"></a>`tiling_overlap_percent` | `0.0` | number | between 0 and 50 | [`update_settings`](#ScopeSession.update_settings) | How much neighboring tiles overlap when a protocol is tiled, in percent of a field. |
| <a id="setting.show_step_locations"></a>`show_step_locations` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings), a preference | The GUI's stage map marks the loaded protocol's step positions. |
| <a id="setting.protocol_led_on"></a>`protocol_led_on` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | Going to a protocol step lights the step's channel at its current, on the step's first visit; off leaves every channel dark. A run is not changed. |
| <a id="setting.keep_led_between_steps"></a>`keep_led_between_steps` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings) | A run keeps the LED lit across a move when the next capture uses the same channel; off for an autofocus scan. |
| <a id="setting.stimulation_enabled"></a>`stimulation_enabled` | `false` | bool | true or false | [`update_settings`](#ScopeSession.update_settings), a preference | The GUI shows the stimulation controls on the fluorescence channels, on a board whose firmware stimulates. |
| <a id="setting.lvp_lock_port"></a>`lvp_lock_port` | `43101` | number | -- | the installation's settings file only | The local port the single-instance lock holds, so one program at a time drives a scope from this installation; read before the settings are prepared. |
| <a id="setting.rest_api.enabled"></a>`rest_api.enabled` | `false` | bool | -- | the installation's settings file only | Whether the GUI serves the REST API beside its window. |
| <a id="setting.rest_api.port"></a>`rest_api.port` | `8000` | number | -- | the installation's settings file only | The TCP port the REST server listens on. |
| <a id="setting.rest_api.address"></a>`rest_api.address` | `"127.0.0.1"` | string | -- | the installation's settings file only | The one IP address of this computer the REST server listens on; a loopback address serves this computer alone. |
| <a id="setting.rest_api.allowed_clients"></a>`rest_api.allowed_clients` | `[]` | list | -- | the installation's settings file only | The addresses and networks whose requests the REST server answers, any other refused `client_not_allowed`; empty answers every client that reaches the address. |
| <a id="setting.channel.focus"></a>`<channel>.focus` | BF, PC, DF, Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `null` | number or null | -- | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.focus_z_um`](#ChannelSettings.focus_z_um) | -- |
| <a id="setting.channel.autofocus"></a>`<channel>.autofocus` | BF, PC, DF, Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `false` | bool | true or false | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.autofocus`](#ChannelSettings.autofocus) | -- |
| <a id="setting.channel.false_color"></a>`<channel>.false_color` | BF, PC, DF `false`; Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `true` | bool | true or false | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.false_color`](#ChannelSettings.false_color) | -- |
| <a id="setting.channel.display_color"></a>`<channel>.display_color` | BF, PC, DF, Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `null` | string or null | None or a '#rrggbb' color | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.display_color`](#ChannelSettings.display_color) | -- |
| <a id="setting.channel.illumination_ma"></a>`<channel>.illumination_ma` | BF `5.0`; PC, DF `50.0`; Lumi `0.0`; Ex405, Ex488, Ex550, Ex589, Ex640 `250.0` | number | at least 0 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.illumination_ma`](#ChannelSettings.illumination_ma) | -- |
| <a id="setting.channel.sum"></a>`<channel>.sum` | BF, PC, DF, Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `1` | number | a whole number of at least 1 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.frames_summed`](#ChannelSettings.frames_summed) | -- |
| <a id="setting.channel.gain_db"></a>`<channel>.gain_db` | BF, PC, DF `1.0`; Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `10.0` | number | at least 0 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.gain_db`](#ChannelSettings.gain_db) | -- |
| <a id="setting.channel.auto_gain"></a>`<channel>.auto_gain` | BF, PC, DF, Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `false` | bool | -- | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.auto_gain`](#ChannelSettings.auto_gain) | -- |
| <a id="setting.channel.exposure_ms"></a>`<channel>.exposure_ms` | BF `2.0`; PC `5.0`; DF `30.0`; Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `100.0` | number | above 0 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.exposure_ms`](#ChannelSettings.exposure_ms) | -- |
| <a id="setting.channel.acquire"></a>`<channel>.acquire` | BF, PC, DF, Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `null` | string or null | None, or one of `image`, `video` | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.acquire`](#ChannelSettings.acquire) | -- |
| <a id="setting.channel.video_config.duration"></a>`<channel>.video_config.duration` | BF, PC, DF, Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `5` | number | above 0 and at most 3600 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.video_duration_s`](#ChannelSettings.video_duration_s) | -- |
| <a id="setting.channel.composite_brightness_threshold"></a>`<channel>.composite_brightness_threshold` | Lumi, Ex405, Ex488, Ex550, Ex589, Ex640 `50` | number | between 0 and 100 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.composite_brightness_threshold_pct`](#ChannelSettings.composite_brightness_threshold_pct) | -- |
| <a id="setting.channel.stim_config.enabled"></a>`<channel>.stim_config.enabled` | Ex405, Ex488, Ex550, Ex589, Ex640 `false` | bool | true or false | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.stim_enabled`](#ChannelSettings.stim_enabled) | -- |
| <a id="setting.channel.stim_config.illumination_ma"></a>`<channel>.stim_config.illumination_ma` | Ex405, Ex488, Ex550, Ex589, Ex640 `100` | number | at least 0 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.stim_illumination_ma`](#ChannelSettings.stim_illumination_ma) | -- |
| <a id="setting.channel.stim_config.frequency"></a>`<channel>.stim_config.frequency` | Ex405, Ex488, Ex550, Ex589, Ex640 `1` | number | between 0.5 and 6 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.stim_frequency_hz`](#ChannelSettings.stim_frequency_hz) | -- |
| <a id="setting.channel.stim_config.pulse_width"></a>`<channel>.stim_config.pulse_width` | Ex405, Ex488, Ex550, Ex589, Ex640 `10` | number | between 5 and 25 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.stim_pulse_width_ms`](#ChannelSettings.stim_pulse_width_ms) | -- |
| <a id="setting.channel.stim_config.pulse_count"></a>`<channel>.stim_config.pulse_count` | Ex405, Ex488, Ex550, Ex589, Ex640 `100` | number | a whole number between 1 and 300 | [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings) as [`ChannelSettings.stim_pulse_count`](#ChannelSettings.stim_pulse_count) | -- |
