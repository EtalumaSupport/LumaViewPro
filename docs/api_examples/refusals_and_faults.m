% Refusals, one of each cause, over REST from MATLAB: refusals_and_faults.py's,
% on a simulated server running on a copy of LumaViewPro's data/; how to
% start one and run this: README.md here.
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
[status, problem] = request('POST', '/scope/motion/start_move_z', struct('z_um', 1000000));
refused(status, problem, 'position_out_of_range');

% The camera's cable pulled, by the simulator.
call('POST', '/scope/simulation/remove_camera', struct());
fprintf('Not connected: %s\n', strjoin(call('GET', '/scope/unconnected_parts'), ', '));

% A still is answered its job (202 while it runs, 200 once it has ended), and the job fails with the problem:
% a job's read answers 200 however the job ended, its error the problem.
call('POST', '/show_channel', struct('channel', 'BF'));
call('POST', '/light_shown_channel', struct('lit', true));
job = call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
job = call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60');
if ~strcmp(job.status, 'failed')
    error('the still did not fail: %s', jsonencode(job));
end
refused(job.error.status, job.error, 'not_connected');
call('POST', '/light_shown_channel', struct('lit', false));


function refused(status, problem, reason)
% Prints a problem met on purpose; ends the script if it is not the one
% named.
    if ~isstruct(problem) || ~isfield(problem, 'reason') || ~strcmp(problem.reason, reason)
        error('not refused %s: %d %s', reason, status, jsonencode(problem));
    end
    fprintf('%d %s (%s): %s\n', status, problem.reason, problem.cause, problem.detail);
end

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
