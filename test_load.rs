use barellm_loader::ModelLoader;
use std::path::Path;

fn main() {
    println!("Testing .barellm loader...");
    
    match ModelLoader::open(Path::new("test.barellm")) {
        Ok(loader) => {
            println!("✓ Opened .barellm file");
            
            match loader.load_config() {
                Ok(config) => {
                    println!("✓ Loaded config: {}", config.n_embd);
                    println!("  - block_count: {}", config.block_count);
                    println!("  - n_experts: {}", config.n_experts);
                    println!("  - top_k: {}", config.top_k);
                }
                Err(e) => {
                    println!("✗ Failed to load config: {}", e);
                }
            }
        }
        Err(e) => {
            println!("✗ Failed to open: {}", e);
        }
    }
}
