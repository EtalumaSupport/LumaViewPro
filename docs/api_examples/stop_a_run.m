% Stopping a run, over REST from MATLAB: stop_a_run.py's run, on a simulated
% server running on a copy of LumaViewPro's data/; how to start one and run
% this: README.md here.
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
question = call('GET', '/current_slot_objective_question');
confirm = struct('objective_id', question.proposed);
if ~isempty(question.turret_slot)
    confirm.slot = question.turret_slot;
end
call('POST', '/confirm_objective', confirm);

% A brightfield step at each of three wells, a scan every 60 s for an hour.
% A list is a cell array, so struct() is handed it inside another: {{'BF'}}.
call('PUT', '/channel_settings', struct('channel', 'BF', 'acquire', 'image', 'illumination_ma', 5));
protocol = call('POST', '/create_empty_protocol', struct());
for well = {'B2', 'B3', 'B4'}
    move = call('POST', '/scope/motion/start_move_to_well', struct('well', well{1}));
    completed(call('GET', ['/jobs/' move.id], [], 'Prefer', 'wait=60'));
    call('POST', '/add_step', struct('protocol', protocol.handle, 'channels', {{'BF'}}));
end
call('POST', '/set_protocol_schedule', struct('protocol', protocol.handle, 'period_s', 60, 'duration_s', 3600));

% MATLAB has no reader for the event stream, so the events are polled from
% /events/held, each poll after the last: the answer's next is the next
% poll's after. Where the polls begin is read before the run starts, so none
% of its events is missed.
held = call('GET', '/events/held');
after = held.next;
job = call('POST', '/protocol_runner/start_protocol', ...
    struct('protocol', protocol.handle));

% Poll until this run's first scan_ended: for a minute at most, then the run
% is stopped all the same. A poll that fell more than 1024 events behind is
% answered reset, then a status of its own; polling on from its next is
% where it starts again.
scan_ended = false;
for poll = 1:60
    held = call('GET', sprintf('/events/held?after=%d', after));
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
call('POST', ['/jobs/' job.id '/stop']);
job = stopped(call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'));
files = completed(call('GET', ['/jobs/' job.files.id], [], 'Prefer', 'wait=60'));

outcome = job.result;
fprintf('Ended: %s (%s) -- %s\n', outcome.status, outcome.reason, outcome.message);
fprintf('Captured %d of %d\n', outcome.captures.captured, outcome.captures.asked);
fprintf('Images written: %d, in %s\n', files.result.written, job.progress.run_dir.name);


function answer = call(method, path, body, varargin)
% The answer to one request, decoded from JSON. An answer it did not expect,
% a problem among them, ends the script, printed.
    if nargin < 3
        body = [];
    end
    [status, answer] = request(method, path, body, varargin{:});
    if status >= 300
        error('%s %s answered %d:\n%s', method, path, status, jsonencode(answer));
    end
end

function [status, answer] = request(method, path, body, varargin)
% One request to the server: its status, and its answer decoded from JSON
% (empty for none). BODY is a struct sent as JSON, or [] for none; VARARGIN
% is header names and values. The server is this computer's, on the port
% LVP_PORT names (8000 as shipped).
    [status, bytes] = send_request(method, path, body, varargin{:});
    answer = [];
    if ~isempty(bytes)
        answer = jsondecode(native2unicode(bytes(:)', 'UTF-8'));
    end
end

function [status, bytes] = send_request(method, path, body, varargin)
% The status and the raw bytes of the answer to one request.
    port = getenv('LVP_PORT');
    if isempty(port)
        port = '8000';
    end
    header = matlab.net.http.HeaderField.empty;
    for k = 1:2:numel(varargin)
        header(end + 1) = matlab.net.http.HeaderField(varargin{k}, varargin{k + 1}); %#ok<AGROW>
    end
    message = matlab.net.http.RequestMessage(method, header);
    if isstruct(body)
        % Encoded here and sent as its Payload, so MATLAB sends the text
        % as it is.
        message.Header = [message.Header, matlab.net.http.field.ContentTypeField('application/json')];
        message.Body = matlab.net.http.MessageBody();
        message.Body.Payload = jsonencode(body);
    end
    % A 4xx or 5xx is answered, not raised: the caller reads its problem.
    % ConvertResponse off leaves every answer unconverted, a problem's
    % application/problem+json among them; SavePayload keeps its bytes in
    % Payload, which MATLAB otherwise empties.
    options = matlab.net.http.HTTPOptions('ConvertResponse', false, 'SavePayload', true);
    response = message.send(['http://127.0.0.1:' port '/api/v1' path], options);
    status = double(response.StatusCode);
    bytes = response.Body.Payload;
end

function job = completed(job)
% A job's read answers 200 however the job ended, so its end is checked:
% this passes the job on, or ends the script naming how it ended.
    if ~strcmp(job.status, 'completed')
        error('the job ended %s: %s', job.status, jsonencode(job.error));
    end
end

function job = stopped(job)
% As completed, for a job a stop ended: it reads stopped, its result kept.
    if ~strcmp(job.status, 'stopped')
        error('the job ended %s: %s', job.status, jsonencode(job.error));
    end
end
