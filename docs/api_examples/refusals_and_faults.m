% Refusals, one of each cause, over REST from MATLAB: refusals_and_faults.py's,
% on a simulated server running on a copy of LumaViewPro's data/; how to
% start one and run this: README.md here.
% Every request goes through lvp.m, beside this file.
% The server has already homed the scope, so the refusal of a move before
% homing is not shown here.
%
% Every refusal or fault is answered as a problem (application/problem+json):
% its status, a reason to branch on, a cause -- whether the same request could
% succeed later -- and a detail for a person. This meets a move past the
% stage's travel (the request) and a still after the simulator has pulled the
% camera's cable (nothing until a restart), and prints each:
%
%   422 position_out_of_range (request): Z position 1000000 um is outside the travel range 0 to 14000 um.
%   Not connected: camera
%   503 not_connected (restart): The camera is not connected. Check its cable, then restart LumaViewPro.
%
% It pulls the simulated camera's cable: restart the server after it to have
% a camera again.

% The request: a move past the stage's travel is refused whatever the
% scope's state. The problem is the answer itself.
[status, problem] = lvp.request('POST', '/scope/motion/start_move_z', struct('z_um', 1000000));
refused(status, problem, 'position_out_of_range');

% The camera's cable pulled, by the simulator.
lvp.call('POST', '/scope/simulation/remove_camera', struct());
fprintf('Not connected: %s\n', strjoin(lvp.call('GET', '/scope/unconnected_parts'), ', '));

% A still is answered its job (202 while it runs, 200 once it has ended), and the job fails with the problem:
% a job's read answers 200 however the job ended, its error the problem.
lvp.call('POST', '/show_channel', struct('channel', 'BF'));
lvp.call('POST', '/light_shown_channel', struct('lit', true));
job = lvp.call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
job = lvp.ended_as(lvp.call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'), 'failed');
refused(job.error.status, job.error, 'not_connected');
lvp.call('POST', '/light_shown_channel', struct('lit', false));


function refused(status, problem, reason)
% Prints a problem met on purpose; ends the script if it is not the one
% named.
    if ~isstruct(problem) || ~isfield(problem, 'reason') || ~strcmp(problem.reason, reason)
        error('not refused %s: %d %s', reason, status, jsonencode(problem));
    end
    fprintf('%d %s (%s): %s\n', status, problem.reason, problem.cause, problem.detail);
end
