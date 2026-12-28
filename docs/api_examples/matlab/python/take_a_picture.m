% Take one picture, show it, and save it for MATLAB and for other programs.
%
% It lights the channel for the picture alone, and turns it off however it
% ends. It moves nothing but the homing at a first connect, and changes none
% of LumaViewPro's saved settings. It runs on every model.
%
% It leaves in the workspace: pixels, the image (uint8, or uint16 where the
% camera's pixels are deeper), and record, what the scope was when it was
% taken. It saves picture.tiff and picture.mat in the current folder.
%
% It prints, on the simulated scope, once connected:
%
%   1900 x 1900 pixels, 8 bits
%   exposure 2 ms, gain 1 dB
%   brightest pixel 54 of 255
%
% The brightest pixel varies. At 255 of 255 the picture is too bright: lower
% the exposure or the light.

which_scope = 'simulate';   % 'scope' for the microscope itself
channel = 'BF';             % connect_to_scope.m lists yours
light_ma = 5;               % the light's current, in mA
exposure_ms = 2;
gain_db = 1;

session = lvpy.connect(which_scope);
[pixels, record, bits] = take(session, channel, light_ma, exposure_ms, gain_db);

fprintf('%d x %d pixels, %d bits\n', size(pixels, 1), size(pixels, 2), bits);
fprintf('exposure %g ms, gain %g dB\n', record.exposure_ms, record.gain_db);
fprintf('brightest pixel %d of %d\n', max(pixels(:)), 2^bits - 1);

figure('Name', channel);
imagesc(pixels);
axis image;
colormap gray;
colorbar;

imwrite(pixels, 'picture.tiff');
save('picture.mat', 'pixels', 'record');


function [pixels, record, bits] = take(session, channel, light_ma, exposure_ms, gain_db)
    % In a function, so that the light goes off when it ends: done, an error or Ctrl-C.
    dark = onCleanup(@() lvpy.lights_off());
    scope = session.scope;
    scope.camera.set_auto_gain('off');   % else the camera chooses the gain itself
    scope.camera.set_exposure_ms(exposure_ms);
    scope.camera.set_gain_db(gain_db);
    scope.illumination.led_on(channel, light_ma);
    still = session.capture_still();     % waits for a frame taken after the changes above
    pixels = lvpy.picture(still);
    record = lvpy.record(still);
    bits = double(still.significant_bits);
end
