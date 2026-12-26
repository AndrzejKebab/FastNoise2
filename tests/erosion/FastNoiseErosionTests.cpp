#include <FastNoise/FastNoise.h>
#include <FastNoise/Metadata.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    using FastNoise::ErosionFilter;
    using FastNoise::SmartNode;

    int gFailures = 0;
    int gChecks = 0;

    void Check( bool ok, const std::string& what )
    {
        gChecks++;
        if( !ok )
        {
            gFailures++;
            std::cout << "  FAIL: " << what << std::endl;
        }
    }

    constexpr float kFeature = 256.0f;
    constexpr int kSeed = 1337;

    using Samples = std::vector<float>;

    Samples Sample( const SmartNode<const FastNoise::Generator>& node, const Samples& xs, const Samples& ys, int seed = kSeed )
    {
        Samples out( xs.size() );
        node->GenPositionArray2D( out.data(), (int)xs.size(), xs.data(), ys.data(), 0, 0, seed );
        return out;
    }

    // A square of n * n points, row by row
    void Square( float x0, float y0, int n, float step, Samples& xs, Samples& ys )
    {
        xs.clear();
        ys.clear();
        for( int i = 0; i < n * n; i++ )
        {
            xs.push_back( x0 + (float)( i % n ) * step );
            ys.push_back( y0 + (float)( i / n ) * step );
        }
    }

    float MaxDifference( const Samples& a, const Samples& b )
    {
        float worst = 0;
        for( size_t i = 0; i < a.size(); i++ )
        {
            float difference = std::abs( a[i] - b[i] );
            worst = std::isfinite( difference ) ? std::max( worst, difference ) : INFINITY;
        }
        return worst;
    }

    SmartNode<ErosionFilter> NewFilter( SmartNode<const FastNoise::Generator> source, FastSIMD::FeatureSet featureSet = FastSIMD::FeatureSet::Max )
    {
        auto filter = FastNoise::New<ErosionFilter>( featureSet );
        filter->SetSource( source );
        filter->SetScale( kFeature );
        return filter;
    }

    SmartNode<FastNoise::Simplex> NewHills( FastSIMD::FeatureSet featureSet = FastSIMD::FeatureSet::Max )
    {
        auto hills = FastNoise::New<FastNoise::Simplex>( featureSet );
        hills->SetScale( 1100.0f );
        hills->SetOutputMin( 0.0f );
        hills->SetOutputMax( 500.0f );
        return hills;
    }

    // A plane that rises along X
    SmartNode<FastNoise::Gradient> NewRamp( float slope )
    {
        auto ramp = FastNoise::New<FastNoise::Gradient>();
        ramp->SetMultiplier<FastNoise::Dim::X>( slope );
        return ramp;
    }

    // The most the filter can add: a target of 1 in every octave
    float Reach( float strength, float gain, int octaves )
    {
        float reach = 0;
        for( int i = 0; i < octaves; i++ )
        {
            reach += strength * kFeature * std::pow( gain, (float)i );
        }
        return reach;
    }

    void TestLevelGroundMovesToTheFadeTarget()
    {
        std::cout << "Level ground moves to the fade target" << std::endl;
        Samples xs, ys;
        Square( -900, 40000, 24, 37.0f, xs, ys );
        float reach = Reach( 0.22f, 0.5f, 5 );

        struct Case
        {
            float height, target;
        };
        for( Case c: { Case{ 0, -1 }, Case{ 250, 0 }, Case{ 375, 0.5f }, Case{ 500, 1 }, Case{ 9000, 1 }, Case{ -9000, -1 } } )
        {
            auto level = FastNoise::New<FastNoise::Constant>();
            level->SetValue( c.height );
            Samples expected( xs.size(), c.height + c.target * reach );
            Check( MaxDifference( Sample( NewFilter( level ), xs, ys ), expected ) < 0.01f, "level ground at height " + std::to_string( c.height ) );
        }
    }

    void TestAConnectedFadeTargetReplacesTheHeights()
    {
        std::cout << "A connected fade target replaces the heights" << std::endl;
        Samples xs, ys;
        Square( 0, 0, 24, 37.0f, xs, ys );

        auto level = FastNoise::New<FastNoise::Constant>();
        level->SetValue( 500.0f );
        auto target = FastNoise::New<FastNoise::Constant>();
        target->SetValue( -0.25f );

        auto filter = NewFilter( level );
        filter->SetFadeTarget( target );
        Samples expected( xs.size(), 500.0f - 0.25f * Reach( 0.22f, 0.5f, 5 ) );
        Check( MaxDifference( Sample( filter, xs, ys ), expected ) < 0.01f, "the connected node is the target" );

        auto shifted = NewFilter( level );
        shifted->SetFadeTarget( -1.25f );
        Check( MaxDifference( Sample( shifted, xs, ys ), expected ) < 0.01f, "a number moves the target the heights give" );
    }

    void TestNoStrengthIsTheSource()
    {
        std::cout << "No strength gives the source" << std::endl;
        Samples xs, ys;
        Square( -5000, 7000, 48, 53.0f, xs, ys );
        auto filter = NewFilter( NewHills() );
        filter->SetStrength( 0.0f );
        Check( MaxDifference( Sample( filter, xs, ys ), Sample( NewHills(), xs, ys ) ) < 0.001f, "strength 0" );
    }

    void TestGulliesRunDownTheSlope()
    {
        std::cout << "Gullies run down the slope, equally at every angle, and are about one Feature Scale wide" << std::endl;
        for( float degrees: { 0.0f, 35.0f, 90.0f, 135.0f, 200.0f } )
        {
            float turn = degrees * 3.14159265f / 180.0f;
            float slope = 0.7f;
            auto plane = FastNoise::New<FastNoise::Gradient>();
            plane->SetMultiplier<FastNoise::Dim::X>( slope * std::cos( turn ) );
            plane->SetMultiplier<FastNoise::Dim::Y>( slope * std::sin( turn ) );
            auto filter = NewFilter( plane );
            filter->SetOctaveCount( 1 );

            const int kCount = 4096;
            const float kStep = 8.0f;
            float roughness[2] = {}, crossings = 0;
            for( int across = 0; across < 2; across++ )
            {
                float dx = across ? -std::sin( turn ) : std::cos( turn );
                float dy = across ? std::cos( turn ) : std::sin( turn );
                for( int line = 0; line < 64; line++ )
                {
                    Samples xs, ys;
                    for( int i = 0; i < kCount; i++ )
                    {
                        xs.push_back( dx * kStep * (float)i - dy * 997.0f * (float)line );
                        ys.push_back( dy * kStep * (float)i + dx * 997.0f * (float)line );
                    }
                    Samples cut = Sample( filter, xs, ys ), ground = Sample( plane, xs, ys );
                    for( int i = 1; i < kCount; i++ )
                    {
                        float before = cut[i - 1] - ground[i - 1], after = cut[i] - ground[i];
                        roughness[across] += ( after - before ) * ( after - before );
                        crossings += across && ( before < 0 ) != ( after < 0 ) ? 1.0f : 0.0f;
                    }
                }
            }
            float width = 2.0f * 64.0f * kCount * kStep / crossings;
            std::string at = " at " + std::to_string( (int)degrees ) + " degrees";
            Check( roughness[1] > 9.0f * roughness[0] && roughness[1] < 11.5f * roughness[0], "the ground changes across the slope" + at + ", ratio " + std::to_string( roughness[1] / roughness[0] ) );
            Check( width > 0.88f * kFeature && width < 0.95f * kFeature, "gully width" + at + " is " + std::to_string( width ) );
        }
    }

    void TestTheGroundHasNoStep()
    {
        std::cout << "The ground has no step" << std::endl;
        for( float rounding: { 0.0f, 0.5f } )
        {
            for( float normalization: { 0.0f, 0.5f, 1.0f } )
            {
                auto filter = NewFilter( NewHills() );
                filter->SetRidgeRounding( rounding );
                filter->SetCreaseRounding( rounding );
                filter->SetNormalization( normalization );

                // A step keeps its size when the points move closer, a slope does not
                float worst[2] = {};
                for( int fine = 0; fine < 2; fine++ )
                {
                    const int kCount = 1 << 16;
                    float step = fine ? 1.0f / 16 : 1.0f / 4;
                    for( int line = 0; line < 8; line++ )
                    {
                        Samples xs, ys;
                        for( int i = 0; i < kCount; i++ )
                        {
                            xs.push_back( (float)i * step );
                            ys.push_back( 700.0f * (float)line + 0.37f * (float)i * step );
                        }
                        Samples cut = Sample( filter, xs, ys );
                        for( int i = 1; i < kCount; i++ )
                        {
                            worst[fine] = std::max( worst[fine], std::abs( cut[i] - cut[i - 1] ) );
                        }
                    }
                }
                std::string label = "rounding " + std::to_string( rounding ) + ", normalization " + std::to_string( normalization );
                std::cout << "    " << label << ": largest change " << worst[0] << " over 1/4, " << worst[1] << " over 1/16" << std::endl;
                Check( worst[1] < 0.5f * worst[0], label );
            }
        }
    }

    void TestTheOffsetStaysInItsReach()
    {
        std::cout << "The offset stays in its reach" << std::endl;
        Samples xs, ys;
        Square( -60000, 90000, 300, 41.0f, xs, ys );
        Samples difference = Sample( NewFilter( NewHills() ), xs, ys );
        Samples source = Sample( NewHills(), xs, ys );
        Check( MaxDifference( difference, source ) <= Reach( 0.22f, 0.5f, 5 ) * 1.001f, "offset" );
    }

    void TestASourceWithoutASlopeGivesTheSameGullies()
    {
        std::cout << "A source without an exact slope gives the same gullies" << std::endl;
        Samples xs, ys;
        Square( -3000, 12000, 200, 17.0f, xs, ys );

        auto same = FastNoise::New<FastNoise::Remap>();
        same->SetSource( NewHills() );
        same->SetFromMin( 0.0f );
        same->SetFromMax( 1.0f );
        same->SetToMin( 0.0f );
        same->SetToMax( 1.0f );

        Samples exact = Sample( NewFilter( NewHills() ), xs, ys ), sampled = Sample( NewFilter( same ), xs, ys );
        double sum = 0;
        for( size_t i = 0; i < exact.size(); i++ )
        {
            sum += std::abs( exact[i] - sampled[i] );
        }
        double mean = sum / (double)exact.size();
        std::cout << "    mean difference " << mean << ", largest " << MaxDifference( exact, sampled ) << std::endl;
        Check( mean < 0.005 * kFeature, "mean difference " + std::to_string( mean ) );
    }

    void TestTheThirdAxisReachesOnlyTheSource()
    {
        std::cout << "The third and fourth axes reach only the source" << std::endl;
        auto ramp = NewRamp( 0.5f );
        ramp->SetMultiplier<FastNoise::Dim::Z>( 2.0f );
        ramp->SetMultiplier<FastNoise::Dim::W>( -1.0f );
        auto target = FastNoise::New<FastNoise::Constant>();
        target->SetValue( 0.3f );
        auto filter = NewFilter( ramp );
        filter->SetFadeTarget( target );

        Samples xs, ys;
        Square( 100, 200, 32, 19.0f, xs, ys );
        Samples zs( xs.size(), 40.0f ), ws( xs.size(), 7.0f ), flat = Sample( filter, xs, ys ), volume( xs.size() ), four( xs.size() );
        filter->GenPositionArray3D( volume.data(), (int)xs.size(), xs.data(), ys.data(), zs.data(), 0, 0, 0, kSeed );
        filter->GenPositionArray4D( four.data(), (int)xs.size(), xs.data(), ys.data(), zs.data(), ws.data(), 0, 0, 0, 0, kSeed );
        for( float& value: volume )
        {
            value -= 80.0f;
        }
        for( float& value: four )
        {
            value -= 73.0f;
        }
        Check( MaxDifference( flat, volume ) < 0.05f, "3D" );
        Check( MaxDifference( flat, four ) < 0.05f, "4D" );
    }

    void TestSeeds()
    {
        std::cout << "The seed offset moves the gullies and not the source" << std::endl;
        Samples xs, ys;
        Square( 0, 0, 64, 31.0f, xs, ys );
        auto ramp = NewRamp( 0.6f );
        auto plain = NewFilter( ramp ), offset = NewFilter( ramp );
        offset->SetSeedOffset( 91 );
        Check( MaxDifference( Sample( plain, xs, ys ), Sample( offset, xs, ys ) ) > 10.0f, "the offset gives other gullies" );
        Check( MaxDifference( Sample( plain, xs, ys, kSeed + 91 ), Sample( offset, xs, ys ) ) == 0.0f, "the offset is added to the seed" );
        offset->SetStrength( 0.0f );
        Check( MaxDifference( Sample( ramp, xs, ys ), Sample( offset, xs, ys ) ) < 0.001f, "the source keeps the seed" );
    }

    void TestFeatureSets()
    {
        std::cout << "Every SIMD level gives the same ground" << std::endl;
        Samples xs, ys;
        Square( -20000, 31000, 200, 23.0f, xs, ys );
        FastSIMD::FeatureSet best = FastNoise::New<FastNoise::Constant>()->GetActiveFeatureSet();
        Samples reference = Sample( NewFilter( NewHills() ), xs, ys );
        for( FastSIMD::FeatureSet level: { FastSIMD::FeatureSet::SSE2, FastSIMD::FeatureSet::SSE41, FastSIMD::FeatureSet::AVX2, FastSIMD::FeatureSet::AVX512, FastSIMD::FeatureSet::AARCH64 } )
        {
            if( level > best )
            {
                continue;
            }
            auto filter = NewFilter( NewHills( level ), level );
            if( !filter || filter->GetActiveFeatureSet() != level )
            {
                continue;
            }
            float worst = MaxDifference( Sample( filter, xs, ys ), reference );
            std::cout << "    level " << (int)level << ": largest difference " << worst << std::endl;
            Check( worst < 0.1f, "SIMD level " + std::to_string( (int)level ) );
        }
    }

    void TestMetadata()
    {
        std::cout << "Metadata" << std::endl;
        const FastNoise::Metadata& meta = FastNoise::Metadata::Get<ErosionFilter>();
        Check( std::string( meta.name ) == "ErosionFilter", "name" );
        Check( *( FastNoise::Metadata::GetAll().end() - 1 ) == &meta, "the last node, so older encoded trees keep their meaning" );

        for( const auto& variable: meta.memberVariables )
        {
            Check( std::string( variable.description ).size() > 0, std::string( variable.name ) + " has a description" );
        }

        std::vector<std::unique_ptr<FastNoise::NodeData>> store;
        store.emplace_back( std::make_unique<FastNoise::NodeData>( &meta ) );
        FastNoise::NodeData* root = store.back().get();
        store.emplace_back( std::make_unique<FastNoise::NodeData>( &FastNoise::Metadata::Get<FastNoise::Simplex>() ) );
        root->nodeLookups[0] = store.back().get();
        auto decoded = FastNoise::NewFromEncodedNodeTree( FastNoise::Metadata::SerialiseNodeData( root ).c_str() );

        auto plain = FastNoise::New<ErosionFilter>();
        plain->SetSource( FastNoise::New<FastNoise::Simplex>() );
        Samples xs, ys;
        Square( 0, 0, 32, 5.0f, xs, ys );
        Check( decoded && MaxDifference( Sample( decoded, xs, ys ), Sample( plain, xs, ys ) ) == 0.0f, "the metadata defaults are the node's defaults" );
    }
} // namespace

int main()
{
    TestLevelGroundMovesToTheFadeTarget();
    TestAConnectedFadeTargetReplacesTheHeights();
    TestNoStrengthIsTheSource();
    TestGulliesRunDownTheSlope();
    TestTheGroundHasNoStep();
    TestTheOffsetStaysInItsReach();
    TestASourceWithoutASlopeGivesTheSameGullies();
    TestTheThirdAxisReachesOnlyTheSource();
    TestSeeds();
    TestFeatureSets();
    TestMetadata();

    std::cout << gChecks << " checks, " << gFailures << " failures" << std::endl;
    return gFailures ? 1 : 0;
}
