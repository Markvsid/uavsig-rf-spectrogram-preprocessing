function folders = run_drone_clahe(sampleFile,segmentIndex)
%RUN_DRONE_CLAHE Apply and display the established sweep for one drone capture.
% run_drone_clahe('drone_3000_02.mat') displays its first 5.24288 ms segment.
% Generates the same nine settings and baseline in linear and dB domains.
if nargin < 1, sampleFile = 'drone_3000_02.mat'; end
if nargin < 2, segmentIndex = 1; end
folders.linear = run_clahe_experiment(segmentIndex,'linear',sampleFile);
folders.db = run_clahe_experiment(segmentIndex,'db',sampleFile);
end
