#pragma once
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>

// 定义结构体
struct LyricData {
    int index;          // 索引
    std::string lyric;  // 歌词
    double s_time;      // 开始时间
    double e_time;      // 结束时间
    double shift;       // 偏移量
};

// 优化版本：更健壮的CSV解析
std::vector<LyricData> readLyricCSV(const std::string& filename) {
    std::vector<LyricData> lyrics;
    std::ifstream file(filename);
    
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return lyrics;
    }
    
    std::string line;
    // 跳过表头
    std::getline(file, line);
    
    int lineNum = 0;
    while (std::getline(file, line)) {
        lineNum++;
        
        // 跳过空行
        if (line.empty()) continue;
        
        std::vector<std::string> tokens;
        std::istringstream ss(line);
        std::string token;
        
        // 分割逗号
        while (std::getline(ss, token, ',')) {
            tokens.push_back(token);
        }
        
        // 确保有足够的列
        if (tokens.size() < 5) {
            std::cerr << "第" << lineNum << "行列数不足: " << line << std::endl;
            continue;
        }
        
        try {
            LyricData data;
            data.index = std::stoi(tokens[0]);
            data.lyric = tokens[1];
            data.s_time = std::stod(tokens[2]);
            data.e_time = std::stod(tokens[3]);
            data.shift = std::stod(tokens[4]);
            
            lyrics.push_back(data);
        }
        catch (const std::exception& e) {
            std::cerr << "第" << lineNum << "行数据格式错误: " << line << " - " << e.what() << std::endl;
            continue;
        }
    }
    
    file.close();
    return lyrics;
}

// 打印数据
void printLyrics(const std::vector<LyricData>& lyrics) {
    std::cout << "读取到 " << lyrics.size() << " 行数据:" << std::endl;
    std::cout << "=================================" << std::endl;
    
    for (const auto& lyric : lyrics) {
        std::cout << lyric.index << "\t"
                  << lyric.lyric << "\t"
                  << lyric.s_time << "\t"
                  << lyric.e_time << "\t"
                  << lyric.shift << std::endl;
    }
}

LyricData& findPreviousLyric(std::vector<LyricData>& lyrics, double time) {
    if (lyrics.empty()) {
        throw std::runtime_error("数据为空");
    }
    
    if (time <= lyrics.front().s_time) {
        throw std::out_of_range("时间在第一行之前");
    }
    
    // 使用upper_bound找到第一个大于time的元素
    auto it = std::upper_bound(lyrics.begin(), lyrics.end(), time,
        [](double t, const LyricData& ld) {
            return t < ld.s_time;
        });
    
    // 返回前一个元素
    return *(it - 1);
}