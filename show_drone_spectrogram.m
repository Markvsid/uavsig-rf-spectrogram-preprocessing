function [fig, powerImage] = show_drone_spectrogram(segmentIndex)
%SHOW_DRONE_SPECTROGRAM Display the drone sample like paper Figure 6(a).
% Run show_drone_spectrogram, or pass a segment number to view a later
% 5.24288 ms segment. Outputs drone_spectrogram.png and .fig.
if nargin == 0
    segmentIndex = 1;
end
projectDir = fileparts(mfilename('fullpath'));
sampleFile = fullfile(projectDir, 'Sample Data', 'drone_2000_02.mat');
[fig, powerImage] = show_sample_spectrogram(segmentIndex, sampleFile);
end
