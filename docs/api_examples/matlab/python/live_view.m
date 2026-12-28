% The live picture in a window, with a button to start and stop it.
%
% Press Start and Stop as often as you like, and close the window to end.
% The light is on only while the picture runs, and goes off however it ends.
% It moves nothing but the homing at a first connect, and changes none of
% LumaViewPro's saved settings. It runs on every model.
%
% It leaves in the workspace: pixels, the last frame shown, whole and at the
% camera's own depth ([] if none was).
%
% It prints, once the window is closed:
%
%   Showed 412 frames, 30.1 a second
%
% Both numbers vary.

which_scope = 'simulate';   % 'scope' for the microscope itself
channel = 'BF';             % connect_to_scope.m lists yours
light_ma = 5;               % the light's current, in mA
exposure_ms = 2;
gain_db = 1;
width_px = 800;             % the picture's width on the screen; smaller is faster

session = lvpy.connect(which_scope);
session.scope.camera.set_auto_gain('off');   % else the camera chooses the gain itself
session.scope.camera.set_exposure_ms(exposure_ms);
session.scope.camera.set_gain_db(gain_db);
pixels = watch(session.scope, channel, light_ma, width_px);


function pixels = watch(scope, channel, light_ma, width_px)
    % The camera puts each frame in "newest", which holds one: the loop
    % shows the latest and never falls behind.
    newest = py.collections.deque(maxlen=int32(1));
    put = py.getattr(newest, 'append');
    ending = onCleanup(@() finish(scope, put));
    scope.imaging.add_frame_listener(put, name='MATLAB live view');

    window = figure('Name', 'Live view', 'NumberTitle', 'off');
    button = uicontrol(window, 'Style', 'togglebutton', 'String', 'Start', ...
        'Position', [10 10 80 28]);
    shown = [];
    frame = [];
    frames = 0;
    seconds = 0;
    running = false;
    while true
        drawnow;                 % lets MATLAB see the button and the window
        if ~isvalid(window)
            break
        end
        if button.Value ~= running
            running = logical(button.Value);
            if running
                scope.illumination.led_on(channel, light_ma);
                button.String = 'Stop';
                started = tic;
            else
                scope.illumination.led_off(channel);
                button.String = 'Start';
                seconds = seconds + toc(started);
            end
            newest.clear();
        end
        if ~running || double(py.len(newest)) == 0
            pause(0.005);
            continue
        end
        frame = newest.pop();
        picture = uint8(scope.imaging.display_pixels(frame, int32(width_px)));
        if isempty(shown)
            figure(window);
            shown = imagesc(picture, [0 255]);
            axis image off;
            colormap gray;
        else
            shown.CData = picture;
        end
        frames = frames + 1;
    end
    if running
        seconds = seconds + toc(started);
    end

    pixels = [];
    if ~isempty(frame)
        pixels = lvpy.picture(frame);
        fprintf('Showed %d frames, %.1f a second\n', frames, frames / seconds);
    end
end


function finish(scope, put)
    % The light first; then the frames, if the scope is still open.
    if lvpy.lights_off()
        scope.imaging.remove_frame_listener(put);
    end
end
