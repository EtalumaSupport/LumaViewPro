% Stopping a run, over REST from MATLAB: stop_a_run.py's run, on a simulated
% server running on a copy of LumaViewPro's data/; how to start one and run
% this: README.md here.
% Every request goes through lvp.m, beside this file.
% The scope has already run the startup motion.
%
% It starts an hour-long timed protocol over three wells, a scan a minute,
% follows the run's events until its first scan has ended, and stops it. A
% stop only asks: the run unwinds, puts the scope back and ends aborted, and
% the images it took are still written. It prints how the run ended and what
% it kept:
%
%   Ended: aborted (stopped) -- The run was stopped by a REST client.
%   Captured 3 of 180
%   Images written: 3, in ProtocolData/20261130_081047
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

% A brightfield step at each of three wells, a scan every 60 s for an hour.
% A list is a cell array, so struct() is handed it inside another: {{'BF'}}.
lvp.call('PUT', '/channel_settings', struct('channel', 'BF', 'acquire', 'image', 'illumination_ma', 5));
protocol = lvp.call('POST', '/create_empty_protocol', struct());
for well = {'B2', 'B3', 'B4'}
    move = lvp.call('POST', '/scope/motion/start_move_to_well', struct('well', well{1}));
    lvp.ended_as(lvp.wait(move), 'completed');
    lvp.call('POST', '/add_step', struct('protocol', protocol.handle, 'channels', {{'BF'}}));
end
lvp.call('POST', '/set_protocol_schedule', struct('protocol', protocol.handle, 'period_s', 60, 'duration_s', 3600));

% MATLAB has no reader for the event stream, so the events are polled from
% /events/held, each poll after the last: the answer's next is the next
% poll's after. Where the polls begin is read before the run starts, so none
% of its events is missed.
held = lvp.call('GET', '/events/held');
after = held.next;
job = lvp.call('POST', '/protocol_runner/start_protocol', ...
    struct('protocol', protocol.handle));
% The run holds its protocol, so its handle is forgotten here: the server
% holds a handle until a client forgets it, and refuses a new one at 1000.
% Forgetting lets go of the id, never of the protocol or the run.
lvp.call('DELETE', ['/handles/Protocol/' protocol.handle]);

% Poll until this run's first scan_ended: for a minute at most, then the run
% is stopped all the same. A poll that fell more than 1024 events behind is
% answered reset, then a status of its own; polling on from its next is
% where it starts again.
scan_ended = false;
for poll = 1:60
    held = lvp.call('GET', sprintf('/events/held?after=%d', after));
    for k = 1:numel(held.events)
        event = held.events(k);
        scan_ended = scan_ended || (strcmp(event.event, 'scan_ended') ...
            && strcmp(event.data.run.job, job.id));
    end
    if scan_ended
        break
    end
    after = held.next;
    pause(1);
end

% The job's stop only asks, and the run ends on its own. The job reads
% stopped, its result the run aborted, reason stopped; the run's images keep
% writing after it ends, so its files job is waited on too.
lvp.call('POST', ['/jobs/' job.id '/stop']);
job = lvp.ended_as(lvp.wait(job), 'stopped');
files = lvp.ended_as(lvp.wait(job.files), 'completed');

outcome = job.result;
fprintf('Ended: %s (%s) -- %s\n', outcome.status, outcome.reason, outcome.message);
fprintf('Captured %d of %d\n', outcome.captures.captured, outcome.captures.asked);
fprintf('Images written: %d, in %s\n', files.result.written, job.progress.run_dir.name);
