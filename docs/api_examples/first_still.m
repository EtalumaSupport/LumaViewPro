% A first saved still, over REST from MATLAB: first_still.py's still, on a
% simulated server running on a copy of LumaViewPro's data/; how to start
% one and run this: README.md here.
% The scope has already run the startup motion.
%
% It prints the file, what its record says and its brightest pixel, read
% from the file it downloads, still.tiff, in the current folder:
%
%   Saved Manual/live_B2_BF_000001.tiff
%     channel BF, well B2
%     exposure 2 ms, gain 1 dB
%     brightest pixel 52 of 255
%
% The number after BF_ counts the stills saved; the brightest pixel is the
% simulated specimen's, lit and below 255. On a scope with no XY stage (an
% LS820) it moves to no well: the file is Manual/live_BF_000001.tiff, and
% the well is blank.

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

% A scope with an XY stage moves over a well; one with focus alone (an
% LS820) takes its still where the sample is.
capabilities = call('GET', '/scope/capabilities');
if capabilities.has_xy_stage
    move = call('POST', '/scope/motion/start_move_to_well', struct('well', 'B2'));
    completed(call('GET', ['/jobs/' move.id], [], 'Prefer', 'wait=60'));
end
call('POST', '/show_channel', struct('channel', 'BF'));
call('POST', '/light_shown_channel', struct('lit', true));

% A still is answered its job (202 while it runs, 200 once it has ended); the job's result is the saved files.
job = call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
job = completed(call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'));
call('POST', '/light_shown_channel', struct('lit', false));

% The pixels come from the saved file, its record inside: a file's name
% carries its folder under the live folder.
still = job.result(1);
download(['/files/' still.file.name], 'still.tiff');
pixels = imread('still.tiff');
fprintf('Saved %s\n', still.file.name);
fprintf('  channel %s, well %s\n', still.channel, still.well_label);
fprintf('  exposure %g ms, gain %g dB\n', still.record.exposure_ms, still.record.gain_db);
fprintf('  brightest pixel %d of %d\n', max(pixels(:)), 2^still.significant_bits - 1);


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
