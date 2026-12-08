function resultsDir = run_clahe_experiment(segmentIndex, inputDomain, sampleFile)
%RUN_CLAHE_EXPERIMENT Process and plot both UAVSig samples at nine settings.
% Requires uv and Python scikit-image/scipy; no MATLAB toolboxes required.
% Uses the first 5.24288 ms segment by default; pass another segment number
% to run that segment in both samples. Original captures remain untouched.
% run_clahe_experiment(1,'db') also produces a separate display-intensity sweep.
% A third argument selects one drone MAT file, isolated in its own result folder.
if nargin == 0, segmentIndex = 1; end
if nargin < 2, inputDomain = 'linear'; end
inputDomain = validatestring(inputDomain, {'linear','db'});
validateattributes(segmentIndex, {'numeric'}, {'scalar','integer','positive','finite'});
projectDir = fileparts(mfilename('fullpath'));
resultsDir = fullfile(projectDir, 'Results', 'CLAHE', sprintf('segment_%03d',segmentIndex));
if strcmp(inputDomain,'db'), resultsDir = fullfile(resultsDir,'db_visualization'); end
kinds = {'controller', 'drone'};
files = {'controller_p1_0110_01.mat', 'drone_2000_02.mat'};
if nargin >= 3
    [sampleFolder,sampleName,sampleExt] = fileparts(sampleFile);
    assert(startsWith(sampleName,'drone_') && strcmpi(sampleExt,'.mat'), ...
        'Select a drone MAT sample.');
    if isempty(sampleFolder), sampleFile = fullfile(projectDir,'Sample Data',sampleFile); end
    assert(isfile(sampleFile), 'Sample not found: %s', sampleFile);
    kinds = {'drone'};
    files = {[sampleName sampleExt]};
    resultsDir = fullfile(projectDir,'Results','CLAHE',sampleName, ...
        sprintf('segment_%03d',segmentIndex));
    if strcmp(inputDomain,'db'), resultsDir = fullfile(resultsDir,'db_visualization'); end
end
fs = 50e6; nfft = 512; frameCount = 512;
rfCenterMHz = 2443.5;
firstSample = (segmentIndex-1)*nfft*frameCount+1;
lastSample = firstSample+nfft*frameCount-1;
segmentStart = (firstSample-1)/fs;
segmentEnd = lastSample/fs;
window = 0.54-0.46*cos(2*pi*(0:nfft-1)'/(nfft-1));

for sample = 1:numel(files)
    sampleDir = fullfile(resultsDir, kinds{sample});
    for child = {'data', 'images', 'plots'}
        if ~isfolder(fullfile(sampleDir,child{1})), mkdir(fullfile(sampleDir,child{1})); end
    end
    if nargin >= 3
        sourceFile = sampleFile;
    else
        sourceFile = fullfile(projectDir, 'Sample Data', files{sample});
    end
    capture = load(sourceFile);
    assert(lastSample <= numel(capture.data), 'Segment is beyond the end of %s.', sourceFile);
    frames = reshape(capture.data(firstSample:lastSample),nfft,frameCount);
    spectrum = fftshift(fft(frames.*window,nfft,1),1)/nfft;
    linearPower = (abs(spectrum).^2).';
    normalizedPower = single((linearPower-min(linearPower(:))) / ...
        max(max(linearPower(:))-min(linearPower(:)), realmin('double')));
    if strcmp(inputDomain,'db')
        % Same dB scale as the reference plots: clip [-140,-30], then map
        % to [0,1]. This is a distinct visual preprocessing experiment.
        powerDb = 10*log10(max(linearPower,realmin('double')));
        normalizedPower = single(min(max((powerDb+140)/110,0),1));
    end
    frequencyMHz = rfCenterMHz+(-nfft/2:nfft/2-1)*fs/nfft/1e6;
    timeMs = ((0:frameCount-1)+0.5)*nfft/fs*1e3;
    if isfield(capture,'end_'), ends = capture.end_; else, ends = capture.('end'); end
    starts = (capture.start-1)/fs; ends = ends/fs;
    selected = find(ends>segmentStart & starts<segmentEnd);
    boxes = zeros(0,4);
    for k = selected(:).'
        left = max(rfCenterMHz+(capture.fc(k)-capture.bw(k)/2)/1e6,rfCenterMHz-fs/2/1e6);
        right = min(rfCenterMHz+(capture.fc(k)+capture.bw(k)/2)/1e6,rfCenterMHz+fs/2/1e6);
        top = (max(starts(k),segmentStart)-segmentStart)*1e3;
        bottom = (min(ends(k),segmentEnd)-segmentStart)*1e3;
        if right>left && bottom>top, boxes(end+1,:) = [left top right-left bottom-top]; end %#ok<AGROW>
    end
    % Keep the exact baseline and plotting geometry alongside every sweep.
    save(fullfile(sampleDir,'data','input.mat'), 'normalizedPower','linearPower', ...
        'frequencyMHz','timeMs','boxes','segmentIndex','firstSample','lastSample', ...
        'sourceFile','fs','nfft','rfCenterMHz','segmentStart','segmentEnd','inputDomain');
    clear capture frames spectrum;
    fprintf('Prepared %s segment %d.\n', kinds{sample}, segmentIndex);
end

uv = fullfile(getenv('HOME'),'.local','bin','uv');
if ~isfile(uv), uv = 'uv'; end
script = fullfile(projectDir,'experiments','clahe','clahe_sweep.py');
sampleArguments = strjoin(cellfun(@shellQuote,kinds,'UniformOutput',false),' ');
command = sprintf('%s run --no-project --with numpy==2.5.4 --with scipy==1.18.1 --with scikit-image==0.26.0 python %s %s --samples %s', ...
    shellQuote(uv), shellQuote(script), shellQuote(resultsDir), sampleArguments);
[status, output] = system(command);
fprintf('%s',output);
assert(status==0, 'CLAHE processing failed; see Python output above.');

% Use the exact same viridis colors as the existing paper-style plots.
reference = findall(groot,'Type','figure','Tag','UAVSigPaperSpectrogram_drone_2000_02');
if isempty(reference)
    referenceFile = fullfile(projectDir,'Results','Reference Spectrograms','drone','drone_spectrogram.fig');
    if isfile(referenceFile)
        reference = openfig(referenceFile,'invisible');
        colors = colormap(reference); close(reference);
    else
        % Derive the palette from the paper plotting function when needed.
        reference = show_drone_spectrogram;
        colors = colormap(reference);
    end
else
    colors = colormap(reference(1));
end

for sample = 1:numel(files)
    sampleDir = fullfile(resultsDir,kinds{sample});
    input = load(fullfile(sampleDir,'data','input.mat'));
    processed = load(fullfile(sampleDir,'data','processed.mat'));
    for variant = 1:size(processed.images,3)
        name = processed.names{variant};
        image = processed.images(:,:,variant);
        % Axis-free grayscale images contain no plot text or label overlays.
        imwrite(uint16(round(double(image)*65535)),fullfile(sampleDir,'images',[name '.png']));
        fig = figure('Visible','off','Color','w','Position',[100 80 820 780]);
        ax = axes(fig,'Position',[0.15 0.17 0.68 0.70]);
        plotVariant(ax,image,input,colors,12,true);
        title(ax,{files{sample},processed.labels{variant}},'Interpreter','none','FontSize',12);
        cb = colorbar(ax); cb.Label.String = 'Normalized intensity';
        exportgraphics(fig,fullfile(sampleDir,'plots',[name '.png']),'Resolution',160);
        close(fig);
    end
    overview = figure('Visible','off','Color','w','Position',[30 60 2400 1100], ...
        'Name',[files{sample} ' - ' inputDomain ' - CLAHE parameter comparison'],'NumberTitle','off');
    layout = tiledlayout(overview,2,5,'TileSpacing','compact','Padding','compact');
    for variant = 1:size(processed.images,3)
        ax = nexttile(layout);
        plotVariant(ax,processed.images(:,:,variant),input,colors,9,false);
        title(ax,processed.labels{variant},'Interpreter','none','FontSize',10);
    end
    title(layout,sprintf('%s | segment %d | %.5f-%.5f ms | %s input', ...
        files{sample},segmentIndex,input.segmentStart*1e3,input.segmentEnd*1e3,inputDomain), ...
        'Interpreter','none','FontSize',16);
    subtitle(layout,'Baseline + CLAHE sweep | all panels use intensity [0,1] | red boxes = original annotations');
    cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'Normalized intensity';
    exportgraphics(overview,fullfile(sampleDir,'comparison.png'),'Resolution',140);
    savefig(overview,fullfile(sampleDir,'comparison.fig'));
    set(overview,'Visible','on');
    fprintf('Saved %s: 10 plots, 10 grayscale images, comparison, and MAT data.\n',kinds{sample});
end
writeReadme(resultsDir,segmentIndex,segmentStart,segmentEnd,inputDomain,files);
fprintf('Finished: %s\n',resultsDir);
end

function plotVariant(ax,image,input,colors,fontSize,fullLabels)
imagesc(ax,input.frequencyMHz,input.timeMs,image);
set(ax,'YDir','reverse','FontSize',fontSize,'TickDir','out');
pbaspect(ax,[1 1 1]); clim(ax,[0 1]); colormap(ax,colors);
df = input.fs/input.nfft/1e6;
xlim(ax,[input.frequencyMHz(1)-df/2 input.frequencyMHz(end)+df/2]);
ylim(ax,[0 (input.segmentEnd-input.segmentStart)*1e3]);
xticks(ax,2425:10:2465); yticks(ax,linspace(0,5.24288,6)); ytickformat(ax,'%.1f');
if fullLabels
    xlabel(ax,{'Frequency (MHz)','(frequency resolution 97.7 kHz)'});
    ylabel(ax,{'Time (ms)','(time resolution 10.24 \mus)'});
else
    xlabel(ax,'Frequency (MHz)'); ylabel(ax,'Time (ms)');
end
hold(ax,'on');
for k=1:size(input.boxes,1)
    rectangle(ax,'Position',input.boxes(k,:),'EdgeColor','r','LineWidth',1);
end
hold(ax,'off');
end

function quoted = shellQuote(value)
quoted = ['''' strrep(value,'''','''"''"''') ''''];
end

function writeReadme(folder,segmentIndex,segmentStart,segmentEnd,inputDomain,files)
fid = fopen(fullfile(folder,'README.md'),'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'# CLAHE parameter sweep\n\n');
fprintf(fid,'Source capture(s): %s.\n\n',strjoin(files,', '));
fprintf(fid,'Segment %d, %.5f to %.5f ms (not the entire one-second recordings).\n\n', ...
    segmentIndex,segmentStart*1e3,segmentEnd*1e3);
fprintf(fid,['## Signal processing\n\n50 MSa/s; 2443.5 MHz RF center; symmetric 512-sample Hamming window; ' ...
    '512-point FFT; 512-sample hop (no overlap); 512 time frames. Rows are time, columns frequency. ' ...
    'Linear power is abs(FFT/512)^2.\n\n']);
if strcmp(inputDomain,'linear')
    fprintf(fid,['INPUT DOMAIN: linear power, independently min-max normalized to [0,1] per segment before CLAHE. ' ...
        'The constant FFT scaling cancels in min-max normalization. No log transform precedes CLAHE. ' ...
        'The separate db_visualization/ subfolder contains the additional display-intensity sweep.\n\n']);
else
    fprintf(fid,['INPUT DOMAIN: logarithmic display intensity. Calculate 10*log10(linear power), clip to [-140,-30] dB, ' ...
        'then map this fixed range to [0,1] before CLAHE. This matches the earlier reference plots\x27 display range. ' ...
        'It is a separate experiment from the paper\x27s normalized linear-power model input.\n\n']);
end
fprintf(fid,['## Parameters\n\nNine combinations: clip limits 0.005, 0.01, 0.03; ' ...
    'tile grids 4x4, 8x8, 16x16 (tile sizes 128x128, 64x64, 32x32 pixels respectively); 256 histogram bins. ' ...
    'Implementation: skimage.exposure.equalize_adapthist. Its output is rescaled to [0,1]. ' ...
    'These clip limits use scikit-image semantics and are not interchangeable with OpenCV clipLimit, ' ...
    'nor guaranteed identical to MATLAB adapthisteq. MATLAB Image Processing Toolbox is unavailable.\n\n']);
fprintf(fid,['## Files\n\n- parameters.csv: each baseline and variant, settings, timing, relative output paths.\n' ...
    '- processing_parameters.json: package versions and implementation details.\n' ...
    '- controller/ and/or drone/: separate results for the selected source samples.\n' ...
    '- comparison.png and comparison.fig: all ten panels with common [0,1] limits.\n' ...
    '- plots/: individually labeled MATLAB figure exports with original red transmission boxes.\n' ...
    '- images/: 16-bit grayscale PNGs, 512x512 pixels, no axes or annotations.\n' ...
    '- data/input.mat: full-precision linear baseline, normalized baseline, annotations, and acquisition settings.\n' ...
    '- data/processed.mat: 512x512x10 float image array, names and labels; baseline first.\n\n']);
fprintf(fid,['The plot exports are saved directly from MATLAB for consistent screenshots. ' ...
    'All panels display normalized intensity [0,1]; input domain is identified above. The earlier paper-style dB plots ' ...
    'are saved separately in Results/Reference Spectrograms. ' ...
    'No classification results or optimal-setting claims are inferred from this visual sweep.\n\n']);
fprintf(fid,['## Reproduce\n\nRun run_clahe_experiment in MATLAB from the project directory. ' ...
    'Pass a segment number to analyze a later segment. Use run_clahe_experiment(1,\x27db\x27) for the display-intensity sweep. Source MAT files stay in Sample Data. ' ...
    'Requires uv plus the Python packages recorded in processing_parameters.json; all rendering uses MATLAB.\n']);
if numel(files)==1
    fprintf(fid,'\nFor this capture, run run_drone_clahe(\x27%s\x27,%d) to regenerate both input domains.\n',files{1},segmentIndex);
end
end
