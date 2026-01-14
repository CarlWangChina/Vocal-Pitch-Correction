#include "RubberBandLiveShifter.h"
#include "RubberBandStretcher.h"
#include "WavFile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "csv_load.h"

// 使用示例
int main(int argc, char* argv[]) {
    // 检查参数
    if (argc != 4) {
        std::cerr << "用法: " << argv[0] << " <CSV文件路径> <音频输入> <音频输出>" << std::endl;
        return 1;
    }
    std::string filename = argv[1];

    std::vector<LyricData> lyrics = readLyricCSV(filename);
    soundstretch::WavInFile wavIn(argv[2]);
    std::cout << "WAV 文件信息:" << std::endl;
    std::cout << "采样率: " << wavIn.getSampleRate() << " Hz" << std::endl;
    std::cout << "位深: " << wavIn.getNumBits() << " bits" << std::endl;
    std::cout << "通道数: " << wavIn.getNumChannels() << std::endl;
    std::cout << "总样本数: " << wavIn.getNumSamples() << std::endl;
    std::cout << "音频时长: " << wavIn.getLengthMS() / 1000.0 << " 秒" << std::endl;
    if (wavIn.getNumChannels() != 1) {
        std::cerr << "仅支持单声道 WAV 文件！" << std::endl;
        return 1;
    }
    soundstretch::WavOutFile wavOut(argv[3], wavIn.getSampleRate(), wavIn.getNumBits(), wavIn.getNumChannels());

    RubberBand::RubberBandLiveShifter shifter(
        wavIn.getSampleRate(),
        wavIn.getNumChannels(),
        0
    );
    size_t shifter_blockSize = shifter.getBlockSize();
    std::cout << "RubberBand 块大小: " << shifter_blockSize << " 样本" << std::endl;
    std::cout << "开始处理音频..." << std::endl;
    std::vector<float> audioBuffer_in(shifter_blockSize), audioBuffer_out(shifter_blockSize);
    int current_sample = 0;
    int current_lyric_index = -1;
    while (current_sample < wavIn.getNumSamples()) {
        double current_time = static_cast<double>(current_sample) / wavIn.getSampleRate();
        try {
            auto& lyric = findPreviousLyric(lyrics, current_time);
            shifter.setPitchScale(std::pow(2.0, lyric.shift / 12.0));
            if (current_lyric_index != lyric.index) {
                current_lyric_index = lyric.index;
                std::cout << "时间 " << current_time << " 秒: 使用第" << lyric.index
                          << "行歌词 '" << lyric.lyric << "'，音高偏移 "
                          << lyric.shift << " 半音" << std::endl;
            }
        } catch (const std::out_of_range& e) {
            // 在第一行之前，保持默认音高
            shifter.setPitchScale(1.0);
        } catch (const std::exception& e) {
            std::cerr << "处理时间 " << current_time << " 时出错: " << e.what() << std::endl;
            shifter.setPitchScale(1.0);
        }
        //填充
        std::fill(audioBuffer_in.begin(), audioBuffer_in.end(), 0.0);
        std::fill(audioBuffer_out.begin(), audioBuffer_out.end(), 0.0);
        size_t numRead = wavIn.read(audioBuffer_in.data(), shifter_blockSize);
        if (numRead == 0) {
            break;
        }
        const float* input_ptr[1] = {audioBuffer_in.data()};
        float* output_ptr[1] = {audioBuffer_out.data()};
        shifter.shift(input_ptr, output_ptr);
        current_sample += numRead;
        wavOut.write(audioBuffer_out.data(), numRead);
    }
    return 0;
}
