% A scan of two wells whose images are kept, over REST from MATLAB: scan.py's
% scan, on a simulated server running on a copy of LumaViewPro's data/; how
% to start one and run this: README.md here.
% The scope has already run the startup motion.
%
% It prints how the run ended, what it captured and wrote, and the run's
% folder, and downloads its first image, first.tiff, into the current folder:
%
%   Ended: completed (completed) -- The run finished normally.
%   Captured 2 of 2
%   Images written: 2, in ProtocolData/20261130_081037
%     ProtocolData/20261130_081037/custom0000_BF_0000.tiff
%     ProtocolData/20261130_081037/custom0001_BF_0000.tiff
%     ProtocolData/20261130_081037/unsaved_protocol.tsv
%     ProtocolData/20261130_081037/protocol_record.tsv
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

% The channels set to acquire are the ones a step captures; a step is added
% where the stage is, on the protocol's plate. A list is a cell array, so
% struct() is handed it inside another: {{'BF'}}.
call('PUT', '/channel_settings', struct('channel', 'BF', 'acquire', 'image', 'illumination_ma', 5));
protocol = call('POST', '/create_empty_protocol', struct());
for well = {'B2', 'B3'}
    move = call('POST', '/scope/motion/start_move_to_well', struct('well', well{1}));
    completed(call('GET', ['/jobs/' move.id], [], 'Prefer', 'wait=60'));
    call('POST', '/add_step', struct('protocol', protocol.handle, 'channels', {{'BF'}}));
end

% A run is answered 202 with its job, which ends as the run lets go of the
% scope, its result the run's outcome; the job's files job ends once the
% run's images are on disk.
job = call('POST', '/protocol_runner/start_single_scan', ...
    struct('protocol', protocol.handle));
job = completed(call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'));
files = completed(call('GET', ['/jobs/' job.files.id], [], 'Prefer', 'wait=60'));

outcome = job.result;
run_dir = job.progress.run_dir.name;
fprintf('Ended: %s (%s) -- %s\n', outcome.status, outcome.reason, outcome.message);
fprintf('Captured %d of %d\n', outcome.captures.captured, outcome.captures.asked);
fprintf('Images written: %d, in %s\n', files.result.written, run_dir);
% An image's name is the run's to choose (on a scope with a turret it
% carries the objective), so it is read from the listing, never built.
listing = call('GET', ['/live_folder_listing?name=' run_dir]);
first = '';
for k = 1:numel(listing)
    fprintf('  %s\n', listing(k).name);
    if isempty(first) && endsWith(listing(k).name, '.tiff')
        first = listing(k).name;
    end
end
download(['/files/' first], 'first.tiff');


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

function download(path, file)
% Saves the file the server answers PATH with to FILE, or ends the script
% with the problem it was answered.
    [status, bytes] = send_request('GET', path, []);
    if status ~= 200
        error('GET %s answered %d:\n%s', path, status, native2unicode(bytes(:)', 'UTF-8'));
    end
    fid = fopen(file, 'w');
    fwrite(fid, bytes);
    fclose(fid);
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
