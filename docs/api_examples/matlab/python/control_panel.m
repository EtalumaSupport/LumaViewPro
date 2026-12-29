% The microscope in one window: live picture, light, camera, focus and stage.
%
% Set the channel, its light, the exposure and the gain; step the focus and
% the stage; press "Image to workspace" for a full picture in the variable
% pixels, with its record in record. Close the window to end. What the scope
% refuses is said in red at the bottom.
%
% The picture keeps running while the scope moves. A real scope really
% moves: start with small steps. The light goes off however it ends. It
% changes none of LumaViewPro's saved settings. It runs on every model; the
% buttons for a focus or a stage your scope has not are gray.
%
% It prints nothing once connected, but at each "Image to workspace":
%
%   Image in pixels, its record in record

which_scope = 'simulate';   % 'scope' for the microscope itself
channel = 'BF';             % what it starts with; connect_to_scope.m lists yours
light_ma = 5;
exposure_ms = 2;
gain_db = 1;
width_px = 800;             % the live picture's width; smaller is faster

session = lvpy.connect(which_scope);
panel(session, channel, light_ma, exposure_ms, gain_db, width_px);


function panel(session, channel, light_ma, exposure_ms, gain_db, width_px)
    scope = session.scope;
    has = scope.capabilities;
    takes = scope.camera.setting_limits;
    channels = cellfun(@char, cell(has.led_channels), 'UniformOutput', false);

    % The camera puts each frame in "newest", which holds one: the loop
    % shows the latest and never falls behind.
    newest = py.collections.deque(maxlen=int32(1));
    put = py.getattr(newest, 'append');
    ending = onCleanup(@() finish(scope, put));

    % The window: the picture on the left, the controls on the right.
    window = uifigure('Name', 'LumaViewPro', 'Position', [100 100 1060 700]);
    whole = uigridlayout(window, [2 2]);
    whole.ColumnWidth = {'1x', 280};
    whole.RowHeight = {'1x', 24};
    picture_axes = uiaxes(whole);
    axis(picture_axes, 'image', 'off');
    colormap(picture_axes, 'gray');
    controls = uigridlayout(whole, [12 2]);
    controls.RowHeight = repmat({28}, 1, 12);
    words = uilabel(whole, 'Text', '', 'FontColor', [0.8 0 0]);
    words.Layout.Column = [1 2];

    label(controls, 'Channel');
    channel_menu = uidropdown(controls, 'Items', channels, 'Value', channel);
    label(controls, 'Light');
    light = uiswitch(controls, 'Items', {'Off', 'On'});
    label(controls, 'Light, mA');
    current = uispinner(controls, 'Value', light_ma, 'Limits', [0 double(has.max_led_ma)]);
    label(controls, 'Exposure, ms');
    exposure = uispinner(controls, 'Value', exposure_ms, ...
        'Limits', [takes.min_exposure_ms, takes.max_exposure_ms]);
    label(controls, 'Gain, dB');
    gain = uispinner(controls, 'Value', gain_db, 'Limits', [takes.min_gain_db, takes.max_gain_db]);

    label(controls, 'Focus step, um');
    z_step = uispinner(controls, 'Value', 10, 'Limits', [0.1 1000]);
    down = uibutton(controls, 'Text', 'Focus down');
    up = uibutton(controls, 'Text', 'Focus up');
    label(controls, 'Stage step, um');
    xy_step = uispinner(controls, 'Value', 200, 'Limits', [1 20000]);
    x_less = uibutton(controls, 'Text', 'X -');
    x_more = uibutton(controls, 'Text', 'X +');
    y_less = uibutton(controls, 'Text', 'Y -');
    y_more = uibutton(controls, 'Text', 'Y +');
    for control = {down, up, z_step}
        control{1}.Enable = logical(has.has_focus);
    end
    for control = {x_less, x_more, y_less, y_more, xy_step}
        control{1}.Enable = logical(has.has_xy_stage);
    end
    keep = uibutton(controls, 'Text', 'Image to workspace');
    keep.Layout.Column = [1 2];

    % What each control does. A move is started and not waited for
    % (start_...), so the picture goes on while the scope moves.
    set_light = @() light_as_shown(scope, channel_menu.Value, light.Value, current.Value);
    channel_menu.ValueChangedFcn = @(~, ~) attempt(words, set_light);
    light.ValueChangedFcn = @(~, ~) attempt(words, set_light);
    current.ValueChangedFcn = @(~, ~) attempt(words, set_light);
    exposure.ValueChangedFcn = @(~, ~) attempt(words, @() scope.camera.set_exposure_ms(exposure.Value));
    gain.ValueChangedFcn = @(~, ~) attempt(words, @() scope.camera.set_gain_db(gain.Value));
    down.ButtonPushedFcn = @(~, ~) attempt(words, @() scope.motion.start_move_z_by(-z_step.Value));
    up.ButtonPushedFcn = @(~, ~) attempt(words, @() scope.motion.start_move_z_by(z_step.Value));
    x_less.ButtonPushedFcn = @(~, ~) attempt(words, @() scope.motion.start_move_xy_by(-xy_step.Value, 0));
    x_more.ButtonPushedFcn = @(~, ~) attempt(words, @() scope.motion.start_move_xy_by(xy_step.Value, 0));
    y_less.ButtonPushedFcn = @(~, ~) attempt(words, @() scope.motion.start_move_xy_by(0, -xy_step.Value));
    y_more.ButtonPushedFcn = @(~, ~) attempt(words, @() scope.motion.start_move_xy_by(0, xy_step.Value));
    keep.ButtonPushedFcn = @(~, ~) attempt(words, @() to_workspace(session));

    scope.camera.set_auto_gain('off');   % else the camera chooses the gain itself
    scope.camera.set_exposure_ms(exposure_ms);
    scope.camera.set_gain_db(gain_db);
    scope.imaging.add_frame_listener(put, name='MATLAB control panel');

    shown = [];
    while true
        drawnow;                 % runs the buttons pressed since the last frame
        if ~isvalid(window)
            break
        end
        if double(py.len(newest)) == 0
            pause(0.005);
            continue
        end
        picture = uint8(scope.imaging.display_pixels(newest.pop(), int32(width_px)));
        if isempty(shown)
            shown = imagesc(picture_axes, picture, [0 255]);
        else
            shown.CData = picture;
        end
    end
end


function label(parent, text)
    uilabel(parent, 'Text', text);
end


function attempt(words, action)
    % Runs what a control does; a refusal is shown in the window.
    words.Text = '';
    try
        action();
    catch problem
        words.Text = strrep(problem.message, newline, ' ');
    end
end


function light_as_shown(scope, channel, light, light_ma)
    % The other channels off first: led_on leaves a light that is on as it is.
    scope.illumination.leds_off();
    if strcmp(light, 'On')
        scope.illumination.led_on(channel, light_ma);
    end
end


function to_workspace(session)
    % A full picture, at the camera's own size and depth. It waits for a move to end.
    still = session.capture_still();
    assignin('base', 'pixels', lvpy.picture(still));
    assignin('base', 'record', lvpy.record(still));
    fprintf('Image in pixels, its record in record\n');
end


function finish(scope, put)
    % The light first; then the frames, if the scope is still open.
    if lvpy.lights_off()
        scope.imaging.remove_frame_listener(put);
    end
end
