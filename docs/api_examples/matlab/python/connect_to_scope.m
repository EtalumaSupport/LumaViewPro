% Connect to the microscope, see what it has, and close it.
%
% It homes the scope, which moves the stage and the focus. It lights nothing
% and changes none of LumaViewPro's saved settings. It runs on every model.
%
% It leaves in the workspace: channels, led_max_ma, exposure_ms, gain_db and
% travel_um, each range as [lowest highest].
%
% It prints, on the simulated scope:
%
%   Starting LumaViewPro's Python
%   Connecting to the simulated scope
%   Homing
%   Ready
%   Channels: BF, PC, DF, Ex405, Ex488, Ex589
%   Light: up to 1000 mA
%   Exposure: 0.014 to 1000 ms
%   Gain: 0 to 48 dB
%   X: 0 to 117000 um
%   Y: 0 to 77000 um
%   Z: 0 to 14000 um
%   Turret: yes
%
% The first two lines come once: Python, once started, stays.

which_scope = 'simulate';   % 'scope' for the microscope itself

session = lvpy.connect(which_scope);
scope = session.scope;
has = scope.capabilities;

channels = cellfun(@char, cell(has.led_channels), 'UniformOutput', false);
led_max_ma = double(has.max_led_ma);
fprintf('Channels: %s\n', strjoin(channels, ', '));
fprintf('Light: up to %g mA\n', led_max_ma);

takes = scope.camera.setting_limits;
exposure_ms = [takes.min_exposure_ms, takes.max_exposure_ms];
gain_db = [takes.min_gain_db, takes.max_gain_db];
fprintf('Exposure: %g to %g ms\n', exposure_ms);
fprintf('Gain: %g to %g dB\n', gain_db);

axes_here = {};
if has.has_xy_stage
    axes_here = {'X', 'Y'};
end
if has.has_focus
    axes_here{end + 1} = 'Z';
end
travel_um = struct();
for k = 1:numel(axes_here)
    travel = scope.motion.axis_limits(axes_here{k});
    travel_um.(axes_here{k}) = [travel.min_um, travel.max_um];
    fprintf('%s: %g to %g um\n', axes_here{k}, travel_um.(axes_here{k}));
end
if has.has_turret
    fprintf('Turret: yes\n');
else
    fprintf('Turret: no\n');
end

lvpy.disconnect();   % the other examples leave the scope open, for the next one
