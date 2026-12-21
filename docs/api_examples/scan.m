% A scan of two wells whose images are kept, over REST from MATLAB: scan.py's
% scan, on a simulated server running on a copy of LumaViewPro's data/; how
% to start one and run this: README.md here.
% Every request goes through lvp.m, beside this file.
% The scope has already run the startup motion.
%
% It prints how the run ended, what it captured and wrote, and the run's
% folder, and downloads its first image, first.tiff, beside this file:
%
%   Ended: completed (completed) -- The run finished normally.
%   Captured 2 of 2
%   Images written: 2, in ProtocolData/20261130_081037
%     ProtocolData/20261130_081037/custom0000_BF_0000.tiff
%     ProtocolData/20261130_081037/custom0001_BF_0000.tiff
%     ProtocolData/20261130_081037/protocol_record.tsv
%     ProtocolData/20261130_081037/unsaved_protocol.tsv
%
% The folder is named for the moment the run started.

% A new install has not been told which objective is mounted, and a saved
% still and a run are refused until it has. Confirm the objective the
% question proposes for the slot in the light path (no slot without a
% turret); once the scope has been told, it proposes what it was told, and
% this changes nothing.
question = lvp.call('GET', '/current_slot_objective_question');
confirm = struct('objective_id', question.proposed);
if ~isempty(question.turret_slot)
    confirm.slot = question.turret_slot;
end
lvp.call('POST', '/confirm_objective', confirm);

% The channels set to acquire are the ones a step captures; a step is added
% where the stage is, on the protocol's plate. A list is a cell array, so
% struct() is handed it inside another: {{'BF'}}.
lvp.call('PUT', '/channel_settings', struct('channel', 'BF', 'acquire', 'image', 'illumination_ma', 5));
protocol = lvp.call('POST', '/create_empty_protocol', struct());
for well = {'B2', 'B3'}
    move = lvp.call('POST', '/scope/motion/start_move_to_well', struct('well', well{1}));
    lvp.ended_as(lvp.wait(move), 'completed');
    lvp.call('POST', '/add_step', struct('protocol', protocol.handle, 'channels', {{'BF'}}));
end

% A run is answered 202 with its job, which ends as the run lets go of the
% scope, its result the run's outcome; the job's files job ends once the
% run's images are on disk.
job = lvp.call('POST', '/protocol_runner/start_single_scan', ...
    struct('protocol', protocol.handle));
% The run holds its protocol, so its handle is forgotten here: the server
% holds a handle until a client forgets it, and refuses a new one at 1000.
% Forgetting lets go of the id, never of the protocol or the run.
lvp.call('DELETE', ['/handles/Protocol/' protocol.handle]);
job = lvp.ended_as(lvp.wait(job), 'completed');
files = lvp.ended_as(lvp.wait(job.files), 'completed');

% The job completes however the run ended: the run's own status says it.
outcome = job.result;
fprintf('Ended: %s (%s) -- %s\n', outcome.status, outcome.reason, outcome.message);
if ~strcmp(outcome.status, 'completed')
    error('the run ended %s: %s', outcome.status, outcome.message);
end
run_dir = files.result.run_dir.name;
fprintf('Captured %d of %d\n', outcome.captures.captured, outcome.captures.asked);
fprintf('Images written: %d, in %s\n', files.result.written, run_dir);
% An image's name is the run's to choose (on a scope with a turret it
% carries the objective), so it is read from the listing, never built.
listing = lvp.call('GET', ['/live_folder_listing?name=' lvp.escaped(run_dir)]);
first = '';
for k = 1:numel(listing)
    fprintf('  %s\n', listing(k).name);
    if isempty(first) && endsWith(listing(k).name, '.tiff')
        first = listing(k).name;
    end
end
lvp.download(['/files/' lvp.escaped(first)], 'first.tiff');
