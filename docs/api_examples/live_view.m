% The live view in a MATLAB figure, over REST: the camera's newest frame,
% shown again and again until the figure is closed, for framing and focusing
% by eye. Against LumaViewPro's window, once its settings turn REST on
% (docs/guide/getting-started.md, "LumaViewPro's window"), or a simulated
% server; how to start one and run this: README.md here.
% Every request goes through lvp.m, beside this file.
%
% It changes nothing on the scope: no light, no channel, no setting, and it
% saves nothing. Light a channel first, in LumaViewPro or with
%   lvp.call('POST', '/light_shown_channel', struct('lit', true));
% else the frames are dark. Each frame is a JPEG at half the camera's width,
% for the eye; a frame to measure is a saved still (first_still.m) or
% POST /still. It prints nothing while it runs, and once the figure is
% closed how many frames it showed and how fast:
%
%   Showed <frames> frames, <rate> a second
%
% The rate is the camera's, the network's and this computer's: the
% simulator's says nothing of a scope's.

% imagesc is base MATLAB: a frame in grey, its pixels square.
shown = imagesc(lvp.live_frame());
colormap gray;
axis image off;
frames = 1;
started = tic;
while true
    % A closed figure is seen here, once drawnow has handled the close.
    drawnow limitrate;
    if ~isvalid(shown)
        break
    end
    shown.CData = lvp.live_frame();
    frames = frames + 1;
end
fprintf('Showed %d frames, %.1f a second\n', frames, frames / toc(started));
