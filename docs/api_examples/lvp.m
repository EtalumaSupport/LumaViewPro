classdef lvp
% LumaViewPro's REST server from MATLAB: one request and its answer.
%
%   answer = lvp.call('GET', '/scope/capabilities');
%   job = lvp.call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
%   job = lvp.ended_as(lvp.call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'), 'completed');
%   [status, problem] = lvp.request('POST', '/scope/motion/start_move_z', struct('z_um', 1000000));
%   lvp.download(['/files/' name], 'still.tiff');
%   pixels = lvp.live_frame();
%
% Every example here calls it; a program of your own uses it by keeping a
% copy of this file in its folder. The server is this computer's, on the
% port LVP_PORT names (8000 as shipped): setenv('LVP_PORT', '8001') for
% another. The guide's MATLAB page (docs/guide/matlab.md) says why it is
% written this way.

    methods (Static)
        function answer = call(method, path, body, varargin)
        % The answer to one request, decoded from JSON. An answer it did not
        % expect, a problem among them, ends the script, printed.
            if nargin < 3
                body = [];
            end
            [status, answer] = lvp.request(method, path, body, varargin{:});
            if status >= 300
                error('%s %s answered %d:\n%s', method, path, status, jsonencode(answer));
            end
        end

        function [status, answer] = request(method, path, body, varargin)
        % One request: its status, and its answer decoded from JSON (empty for
        % none), a refusal's problem among them. BODY is a struct sent as
        % JSON, or [] for none; VARARGIN is header names and values.
            if nargin < 3
                body = [];
            end
            [status, bytes] = lvp.send(method, path, body, varargin{:});
            answer = [];
            if ~isempty(bytes)
                answer = jsondecode(native2unicode(bytes(:)', 'UTF-8'));
            end
        end

        function download(path, file)
        % Saves the file the server answers PATH with to FILE, or ends the
        % script with the problem it was answered.
            [status, bytes] = lvp.send('GET', path, []);
            if status ~= 200
                error('GET %s answered %d:\n%s', path, status, native2unicode(bytes(:)', 'UTF-8'));
            end
            fid = fopen(file, 'w');
            fwrite(fid, bytes);
            fclose(fid);
        end

        function pixels = live_frame()
        % The newest frame of the live view, as an image array: what the
        % camera sees now, saved nowhere and changing no setting
        % (GET /live.jpg, half the camera's width). It ends the script if
        % the camera sends no frame in time.
            pixels = webread(lvp.url('/live.jpg'), weboptions('Timeout', 10));
        end

        function job = ended_as(job, status)
        % A job's read answers 200 however the job ended, so its end is
        % checked: this passes the job on if it ended STATUS ('completed',
        % 'stopped'), or ends the script naming how it ended.
            if ~strcmp(job.status, status)
                error('the job ended %s: %s', job.status, jsonencode(job.error));
            end
        end
    end

    methods (Static, Access = private)
        function address = url(path)
        % PATH's address on this computer's server, at LVP_PORT (8000 unset).
            port = getenv('LVP_PORT');
            if isempty(port)
                port = '8000';
            end
            address = ['http://127.0.0.1:' port '/api/v1' path];
        end

        function [status, bytes] = send(method, path, body, varargin)
        % The status and the raw bytes of the answer to one request.
            header = matlab.net.http.HeaderField.empty;
            for k = 1:2:numel(varargin)
                header(end + 1) = matlab.net.http.HeaderField(varargin{k}, varargin{k + 1}); %#ok<AGROW>
            end
            message = matlab.net.http.RequestMessage(method, header);
            if isempty(body) && any(strcmp(method, {'POST', 'PUT'}))
                % MATLAB warns at a POST or PUT with no body, so one with
                % nothing to send sends {}, which the server reads as none.
                body = struct();
            end
            if isstruct(body)
                % Encoded here and sent as its Payload, so MATLAB sends the
                % text as it is.
                message.Header = [message.Header, matlab.net.http.field.ContentTypeField('application/json')];
                message.Body = matlab.net.http.MessageBody();
                message.Body.Payload = jsonencode(body);
            end
            % A 4xx or 5xx is answered, not raised: the caller reads its
            % problem. ConvertResponse off leaves every answer unconverted, a
            % problem's application/problem+json among them; SavePayload
            % keeps its bytes in Payload, which MATLAB otherwise empties.
            options = matlab.net.http.HTTPOptions('ConvertResponse', false, 'SavePayload', true);
            response = message.send(lvp.url(path), options);
            status = double(response.StatusCode);
            bytes = response.Body.Payload;
        end
    end
end
