% A first saved still, over REST from MATLAB: first_still.py's still, on a
% simulated server running on a copy of LumaViewPro's data/; how to start
% one and run this: README.md here.
% Every request goes through lvp.m, beside this file.
% The scope has already run the startup motion.
%
% It changes what the scope shows: it moves to well B2 where there is an XY
% stage, shows and lights brightfield in place of the channel that was
% showing, and ends with the light off.
%
% It prints the file and what its record says, and downloads the file,
% still.tiff, beside this file:
%
%   Saved Manual/live_B2_BF_000001.tiff
%     channel BF, well B2
%     exposure 2 ms, gain 1 dB
%     brightest pixel 52 of 255
%
% The number after BF_ counts the stills saved; the brightest pixel is the
% simulated specimen's, lit and below 255. On a scope with no XY stage (an
% LS820) it moves to no well: the file is Manual/live_BF_000001.tiff, and
% the well prints as -.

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

% A scope with an XY stage moves over a well; one with focus alone (an
% LS820) takes its still where the sample is.
capabilities = lvp.call('GET', '/scope/capabilities');
if capabilities.has_xy_stage
    move = lvp.call('POST', '/scope/motion/start_move_to_well', struct('well', 'B2'));
    lvp.ended_as(lvp.wait(move), 'completed');
end
lvp.call('POST', '/show_channel', struct('channel', 'BF'));
lvp.call('POST', '/light_shown_channel', struct('lit', true));

% A still is answered its job (202 while it runs, 200 once it has ended); the job's result is the saved files.
% bullseye and crosshairs are the marks a marked copy carries, written
% beside the still; with both false no marked copy is written.
job = lvp.call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
job = lvp.ended_as(lvp.wait(job), 'completed');
lvp.call('POST', '/light_shown_channel', struct('lit', false));

% The pixels come from the saved file, its record inside: a file's name
% carries its folder under the live folder.
% The brightest pixel is the record's, in the frame's own bits: a file of a
% 12-bit frame holds it shifted to fill 16 bits.
still = job.result(1);
lvp.download(['/files/' lvp.escaped(still.file.name)], 'still.tiff');
pixels = imread('still.tiff');
well = still.well_label;   % [] off the plate's wells
if isempty(well)
    well = '-';
end
fprintf('Saved %s\n', still.file.name);
fprintf('  channel %s, well %s\n', still.channel, well);
fprintf('  exposure %g ms, gain %g dB\n', still.record.exposure_ms, still.record.gain_db);
fprintf('  brightest pixel %d of %d\n', still.statistics.maximum, 2^still.significant_bits - 1);
