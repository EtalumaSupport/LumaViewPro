% A still as an array, saved nowhere, over REST from MATLAB:
% still_as_array.py's still, on a simulated server running on a copy of
% LumaViewPro's data/; how to start one and run this: README.md here.
% Every request goes through lvp.m, beside this file.
% The scope has already run the startup motion.
%
% It shows and lights brightfield, takes one still as an image in memory
% (its pixels, the depth they reach, and the record of what the instrument
% was when the frame was taken) and prints them; then it takes 30 more and
% prints how fast:
%
%   1900 x 1900 pixels, uint8
%   8 significant bits: 0 to 255
%   mean 42.1, brightest 54
%   channel BF, exposure 2 ms
%   lit: true, saturated 0.0%
%   Took 30 stills, <rate> a second
%
% The rate is the camera's, the network's and this computer's: the
% simulator's says nothing of a scope's. With the channel's auto-gain on,
% each still takes several frames, and the rate falls with it.

% A still is the shown channel's, the camera holding that channel's stored
% gain and exposure for its frame; lighting the shown channel lights it at
% its stored current. A still saved nowhere is not refused before the
% objective is confirmed: it states no scale.
lvp.call('POST', '/show_channel', struct('channel', 'BF'));
lvp.call('POST', '/light_shown_channel', struct('lit', true));
still = lvp.still(struct('channel', 'BF', 'measure_saturation', true));

pixels = still.image;  % at the camera's own depth
full_scale = 2^still.significant_bits - 1;
fprintf('%d x %d pixels, %s\n', size(pixels, 1), size(pixels, 2), class(pixels));
fprintf('%d significant bits: 0 to %d\n', still.significant_bits, full_scale);
fprintf('mean %.1f, brightest %d\n', mean(double(pixels(:))), max(pixels(:)));
fprintf('channel %s, exposure %g ms\n', still.record.held_channel, still.record.exposure_ms);
fprintf('lit: %s, saturated %.1f%%\n', mat2str(~still.record.dark), 100 * still.record.saturated_fraction);

% Each call keeps the next frame the camera delivers, one request a frame.
stills = 30;
started = tic;
for k = 1:stills
    still = lvp.still(struct('channel', 'BF'));
end
fprintf('Took %d stills, %.1f a second\n', stills, stills / toc(started));
lvp.call('POST', '/light_shown_channel', struct('lit', false));
