class Mometal < Formula
  desc "Native C++/Metal LLM inference engine for Apple Silicon (GGUF, MLX, ANE, SSD MoE streaming)"
  homepage "https://github.com/YOUR_ORG/mometal"
  license "MIT"

  # Option 1 (recommended): point to a prebuilt macOS arm64 release archive built by scripts/package_release.sh
  # Replace YOUR_ORG/mometal, version, and sha256 after publishing a GitHub Release:
  url "https://github.com/YOUR_ORG/mometal/releases/download/v0.9.0-beta/mometal-v0.9.0-beta-macos-arm64.tar.gz"
  version "0.9.0-beta"
  sha256 "REPLACE_WITH_SHA256_FROM_PACKAGE_RELEASE_SH"

  # Option 2: build latest main from source (`brew install --HEAD`)
  head "https://github.com/YOUR_ORG/mometal.git", branch: "main"

  depends_on :macos
  depends_on arch: :arm64

  head do
    depends_on "cmake" => :build
  end

  def install
    if File.exist?("bin/mometal")
      # Prebuilt relocatable archive layout (bin/mometal + share/mometal/shaders/)
      bin.install "bin/mometal"
      (share/"mometal/shaders").install Dir["share/mometal/shaders/*"]
    else
      # Source build (--HEAD)
      system "cmake", "-S", ".", "-B", "build",
             "-DCMAKE_BUILD_TYPE=Release",
             "-DBUILD_TESTING=OFF",
             *std_cmake_args
      system "cmake", "--build", "build", "-j"
      system "cmake", "--install", "build"
    end
  end

  test do
    assert_match "mometal", shell_output("#{bin}/mometal --help")
    assert_predicate share/"mometal/shaders/gemma4.metal", :exist?
    assert_predicate share/"mometal/shaders/flashnext.metal", :exist?
  end
end
